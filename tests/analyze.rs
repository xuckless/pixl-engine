//! `Measure` against the real images in `tests/images/` and synthetic
//! frames: stats, domains, noise, strided sampling, through a lens, oriented.
//!
//! Scenario tests: each one runs a graph through the engine and checks the
//! numbers that come back for internal consistency, not for a magic value.
//! A missing fixture fails the test — it never silently skips.
//!
//! The old `analyze` request and its `Encoded` domain, weights plane, focus
//! and perceptual hash are gone with `analyze`: `Measure` measures the
//! graph's linear working values, and weights/focus/phash have no graph
//! node. The tests that exercised those deleted facts are removed below
//! rather than weakened.

use pixl_engine::graph::Placement;
use pixl_engine::graph::lower::convert::ConvertGraphReport;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::framing::Framing as FramingNode;
use pixl_engine::graph::nodes::pipeline::headroom_ceiling::HeadroomCeiling;
use pixl_engine::graph::nodes::pipeline::lens_correction::LensCorrection as LensNode;
use pixl_engine::graph::nodes::pipeline::measure::Measure as MeasureNode;
use pixl_engine::graph::nodes::pipeline::raw_decode::{RawDecode, RawFrame};
use pixl_engine::graph::nodes::pipeline::raw_develop::{RawDevelop, RawDevelopMode};
use pixl_engine::graph::nodes::pipeline::raw_embedded_preview::RawEmbeddedPreview;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::*;
use pixl_engine::*;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

const JPEG: &str = "jpeg_test.jpeg"; // 6000x4000 RGB 8-bit, Display P3 ICC
const PNG_SDR: &str = "sfsfs.png"; // 3084x1344 RGBA 8-bit
const PQ: &str = "pq_test.heic"; // 1200x523 10-bit, PQ transfer, made from sfsfs.png
const HLG: &str = "hlg_test.heic"; // the same picture with the HLG transfer
const RAW: &str = "raw_test.CR2"; // Canon 6288x4056 Bayer mosaic

/// The working space's luma: PixlRGB's published `Y` row.
const PIXLRGB_LUMA: [f64; 3] = [0.337_743_78, 0.675_387_67, -0.013_131_45];

fn fixture(name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/images")
        .join(name);
    assert!(
        path.exists(),
        "missing fixture {}: the analyze tests run against real images, not synthetic ones",
        path.display()
    );
    if name == PNG_SDR {
        static TAGGED: std::sync::OnceLock<String> = std::sync::OnceLock::new();
        return TAGGED
            .get_or_init(|| {
                let mut bytes = std::fs::read(&path).unwrap();
                let tail = bytes.split_off(8 + 25);
                bytes.extend_from_slice(&png_chunk(b"cICP", &[1, 13, 0, 1]));
                bytes.extend_from_slice(&tail);
                let out = scratch(&format!("sfsfs_srgb_{}.png", env!("CARGO_CRATE_NAME")));
                std::fs::write(&out, bytes).unwrap();
                out
            })
            .clone();
    }
    path.to_string_lossy().into_owned()
}

/// The test-local request shape of the deleted `analyze`, kept so the
/// scenario tests read as before; the knobs map onto one graph `Measure`
/// over a `DecodeFile` (or RAW) pipeline.
#[derive(Clone)]
struct AnalyzeRequest {
    source: Source,
    input: InputFormat,
    raw: Option<RawMode>,
    orientation: Orientation,
    lens: Option<LensCorrection>,
    bins: u32,
    percentiles: Vec<f32>,
    clip_low: f32,
    clip_high: f32,
    hue_bins: u32,
    stride: u32,
    transparent: TransparentPixels,
    threads: u32,
    limits: Option<Limits>,
    noise: bool,
    scopes: Option<ScopeSpec>,
    hdr: Option<HdrSignal>,
    gain_map: Option<GainMapMode>,
    cancel: Option<Arc<CancelToken>>,
}

#[derive(Clone, Copy)]
struct HdrSignal {
    reference_white_nits: f32,
    peak_nits: f32,
}

fn request(input: InputFormat, source: &str) -> AnalyzeRequest {
    AnalyzeRequest {
        source: Source::Path(source.to_string()),
        input,
        raw: None,
        orientation: Orientation::Normal,
        lens: None,
        bins: 256,
        percentiles: vec![0.1, 1.0, 50.0, 99.0, 99.9],
        clip_low: 0.0,
        clip_high: 1.0,
        hue_bins: 36,
        stride: 1,
        transparent: TransparentPixels::Exclude,
        threads: 4,
        limits: None,
        noise: false,
        scopes: None,
        hdr: None,
        gain_map: None,
        cancel: None,
    }
}

fn sum(h: &Histogram) -> u64 {
    h.counts.iter().sum()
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

fn knobs(req: &AnalyzeRequest) -> Measure {
    Measure {
        at: MeasureAt::Working,
        domain: AnalysisDomain::Linear,
        bins: req.bins,
        percentiles: req.percentiles.clone(),
        clip_low: req.clip_low,
        clip_high: req.clip_high,
        hue_bins: req.hue_bins,
        stride: req.stride,
        transparent: req.transparent,
        noise: req.noise,
        scopes: req.scopes.clone(),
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

/// Run `req` as a graph pipeline and return its report and `ImageStats`.
fn analyze_report(req: AnalyzeRequest) -> Result<(RenderReport, ImageStats), PixlError> {
    let mut resources = empty_resources();
    let mut nodes = Vec::new();
    let mut next = 1u128;
    let mut uid = || {
        let u = Uid(next);
        next += 1;
        u
    };
    let source_file = match req.source.clone() {
        Source::Path(p) => FileSource::Path(p),
        Source::Bytes(bytes) => {
            resources.files.insert("src".into(), Arc::new(bytes));
            FileSource::Key("src".into())
        }
    };

    let mut cur;
    let mut info = None;
    match (&req.raw, req.input) {
        (Some(RawMode::EmbeddedPreview), InputFormat::Raw) => {
            cur = uid();
            nodes.push(Node {
                uid: cur,
                name: "source".into(),
                kind: NodeKind::RawEmbeddedPreview(RawEmbeddedPreview {
                    source: source_file,
                    colour: SourceColour::Stated {
                        space: ColorSpaceRef::Srgb,
                    },
                    scale: DecodeScale::Full,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            });
        }
        (
            Some(RawMode::Develop {
                crop,
                resolution,
                dng_opcodes,
                ..
            }),
            InputFormat::Raw,
        ) => {
            let decode = uid();
            nodes.push(Node {
                uid: decode,
                name: "raw/decode".into(),
                kind: NodeKind::RawDecode(RawDecode {
                    source: source_file,
                    dng_opcodes: *dng_opcodes,
                    frame: RawFrame {
                        crop: *crop,
                        resolution: *resolution,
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
                    mode: raw_develop_mode(req.raw.as_ref().unwrap()),
                    colour: SourceColour::Embedded,
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "mosaic".into(),
                    from: decode,
                }],
            });
            cur = develop;
        }
        (
            Some(RawMode::Scene {
                crop,
                resolution,
                dng_opcodes,
                ..
            }),
            InputFormat::Raw,
        ) => {
            let decode = uid();
            nodes.push(Node {
                uid: decode,
                name: "raw/decode".into(),
                kind: NodeKind::RawDecode(RawDecode {
                    source: source_file,
                    dng_opcodes: *dng_opcodes,
                    frame: RawFrame {
                        crop: *crop,
                        resolution: *resolution,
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
                    mode: raw_develop_mode(req.raw.as_ref().unwrap()),
                    colour: SourceColour::Embedded,
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "mosaic".into(),
                    from: decode,
                }],
            });
            cur = develop;
        }
        (None, InputFormat::Raw) => {
            return Err(PixlError::InvalidRequest {
                field: "raw".into(),
                detail: "a RAW source needs its mode".into(),
            });
        }
        (Some(_), _) => {
            return Err(PixlError::InvalidRequest {
                field: "raw".into(),
                detail: "a RAW mode reads InputFormat::Raw".into(),
            });
        }
        (None, _) => {
            // A nonexistent path is left for the graph's own validation (a
            // bad lens must be named before the source is read).
            let exists = match &req.source {
                Source::Path(p) => Path::new(p).exists(),
                Source::Bytes(_) => true,
            };
            let probed = if exists {
                Some(probe(req.source.clone())?)
            } else {
                None
            };
            let (colour, channels) = match &probed {
                Some(i) if i.transfer == SignalTransfer::Hlg => {
                    let colour = match &req.hdr {
                        Some(h) => SourceColour::Hlg {
                            display_peak_nits: h.peak_nits,
                        },
                        None => SourceColour::Embedded,
                    };
                    (colour, if i.channels <= 2 { 1 } else { 3 })
                }
                Some(i) if i.has_icc || i.has_cicp => {
                    (SourceColour::Embedded, if i.channels <= 2 { 1 } else { 3 })
                }
                _ => (
                    SourceColour::Stated {
                        space: ColorSpaceRef::Srgb,
                    },
                    3,
                ),
            };
            let decode = uid();
            nodes.push(Node {
                uid: decode,
                name: "decode".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: source_file,
                    input: req.input,
                    colour,
                    gain_map: req.gain_map.as_ref().map(|m| match m {
                        GainMapMode::Base => {
                            pixl_engine::graph::nodes::pipeline::decode_file::SourceGainMap::Base
                        }
                        GainMapMode::Apply { headroom_stops, .. } => {
                            pixl_engine::graph::nodes::pipeline::decode_file::SourceGainMap::Apply {
                                headroom_stops: *headroom_stops,
                            }
                        }
                    }),
                    scale: DecodeScale::Full,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            });
            cur = decode;
            let _ = channels;
            info = probed;
        }
    }

    // Orientation, then lens correction (the old analysis order).
    if req.orientation != Orientation::Normal {
        let framed = uid();
        nodes.push(Node {
            uid: framed,
            name: "framing".into(),
            kind: NodeKind::Framing(FramingNode {
                exif_orientation_reset: false,
                framing: Framing {
                    orientation: req.orientation,
                    rotate_degrees: 0.0,
                    rotate_resampler: Resampler::Lanczos3,
                    crop: None,
                    transform: None,
                    outside: None,
                },
            }),
            curves: Vec::new(),
            inputs: vec![Input {
                port: "image".into(),
                from: cur,
            }],
        });
        cur = framed;
    }
    if let Some(lens) = &req.lens {
        let channels = info
            .as_ref()
            .map(|i| if i.channels <= 2 { 1 } else { 3 })
            .unwrap_or(3);
        let lensed = uid();
        nodes.push(Node {
            uid: lensed,
            name: "lens".into(),
            kind: NodeKind::LensCorrection(LensNode {
                lens: lens.clone(),
                channels,
            }),
            curves: Vec::new(),
            inputs: vec![Input {
                port: "image".into(),
                from: cur,
            }],
        });
        cur = lensed;
    }
    if let (Some(h), Some(i)) = (&req.hdr, &info)
        && i.transfer != SignalTransfer::Sdr
    {
        let held = uid();
        nodes.push(Node {
            uid: held,
            name: "headroom".into(),
            kind: NodeKind::HeadroomCeiling(HeadroomCeiling {
                peak: MasterPeak::Nits(h.peak_nits),
                ceiling: Ceiling::Nits(h.peak_nits),
            }),
            curves: Vec::new(),
            inputs: vec![Input {
                port: "image".into(),
                from: cur,
            }],
        });
        cur = held;
    }
    let measure = uid();
    nodes.push(Node {
        uid: measure,
        name: "measure".into(),
        kind: NodeKind::Measure(MeasureNode {
            measure: knobs(&req),
            signal: None,
        }),
        curves: Vec::new(),
        inputs: vec![Input {
            port: "image".into(),
            from: cur,
        }],
    });
    let report = render(RenderRequest {
        graph: Graph {
            nodes,
            outputs: vec![Output {
                name: "measure".into(),
                from: measure,
            }],
        },
        outputs: vec!["measure".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(req.threads),
        limits: req.limits,
        cancel: req.cancel,
        cache: None,
        resources,
    })
    .map_err(bare_error)?;
    let stats = stats_from_report(&report)?;
    Ok((report, stats))
}

fn analyze(req: AnalyzeRequest) -> Result<ImageStats, PixlError> {
    analyze_report(req).map(|(_, s)| s)
}

fn stats_from_report(report: &RenderReport) -> Result<ImageStats, PixlError> {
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

fn convert_measure_stats(report: &ConvertGraphReport) -> ImageStats {
    stats_from_report(&report.render).expect("the conversion measured")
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

/// Encode a PNG untagged (the old `analyze` assumed sRGB when untagged).
fn encode_png(img: &Image) -> Vec<u8> {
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
    out
}

#[test]
fn analyzing_the_jpeg_fixture_reports_its_geometry_and_a_full_histogram() {
    let req = request(InputFormat::Jpeg, &fixture(JPEG));
    let stats = analyze(req.clone()).unwrap();

    assert_eq!((stats.width, stats.height, stats.channels), (6000, 4000, 3));
    assert_eq!(stats.depth, Depth::F32);
    assert_eq!(stats.domain, AnalysisDomain::Linear);
    assert_eq!(stats.pixels_measured, 6000 * 4000);
    assert_eq!(stats.space, "linear PixlRGB");

    assert_eq!(stats.histograms.len(), 3);
    for h in &stats.histograms {
        assert_eq!(h.counts.len(), 256);
        assert_eq!(sum(h), stats.pixels_measured);
    }
    assert_eq!(stats.luma_histogram.counts.len(), 256);
    assert_eq!(sum(&stats.luma_histogram), stats.pixels_measured);

    assert_eq!(stats.luma_percentiles.len(), 5);
    for (p, want) in stats.luma_percentiles.iter().zip(&req.percentiles) {
        assert_eq!(
            p.percentile, *want,
            "percentiles come back in request order"
        );
        assert!((0.0..=1.0).contains(&p.value));
    }
    for pair in stats.luma_percentiles.windows(2) {
        assert!(
            pair[0].value <= pair[1].value,
            "percentiles must be monotone: {:?}",
            stats.luma_percentiles
        );
    }

    assert!((0.0..=1.0).contains(&stats.luma_mean));
    assert!(stats.luma_stddev >= 0.0);
    assert_eq!(stats.channel_mean.len(), 3);
    for m in &stats.channel_mean {
        assert!((0.0..=1.0).contains(m));
    }
    for f in stats.clipped_low.iter().chain(&stats.clipped_high) {
        assert!((0.0..=1.0).contains(f));
    }
    assert_eq!(stats.grey_world_gain.len(), 3);
    assert!(stats.grey_world_gain.iter().all(Option::is_some));
    assert!((0.0..=1.0).contains(&stats.mean_saturation));

    // Every measured pixel is either in one hue bin or counted as neutral.
    assert_eq!(stats.hue_histogram.len(), 36);
    let hued: u64 = stats.hue_histogram.iter().map(|b| b.count).sum();
    assert_eq!(hued + stats.neutral_pixels, stats.pixels_measured);
    assert_eq!(stats.hue_histogram[0].hue_start, 0.0);
    assert_eq!(stats.hue_histogram[35].hue_end, 360.0);

    // The stride knob divides the work exactly as stated, not approximately.
    let strided = analyze(AnalyzeRequest { stride: 8, ..req }).unwrap();
    assert_eq!(strided.pixels_measured, 750 * 500);
}

/// The BT.2408 numbers, which are also how the fixtures were made: SDR
/// white at 203 cd/m², HLG for a nominal 1000 cd/m² display.
const HDR: HdrSignal = HdrSignal {
    reference_white_nits: 203.0,
    peak_nits: 1000.0,
};

#[test]
fn hdr_is_measured_against_its_decoded_headroom_and_hlg_needs_its_peak() {
    let path = fixture(PQ);
    // A PQ source decodes with its own 10 000 cd/m² range when the file
    // states no peak; its linear light needs no explicit hdr record.
    let stats = analyze(request(InputFormat::Heif, &path)).unwrap();
    assert!(stats.space.contains("1.0 = 203 cd/m²"), "{}", stats.space);
    assert!(
        (stats.range_max - 10_000.0 / 203.0).abs() < 1e-3,
        "{}",
        stats.range_max
    );
    assert_eq!(stats.depth, Depth::F32);
    assert_eq!(
        stats.pixels_measured,
        u64::from(stats.width) * u64::from(stats.height)
    );
    assert_eq!(sum(&stats.luma_histogram), stats.pixels_measured);

    // HLG's OOTF needs a display peak: `Embedded` is refused by `colour`,
    // and a stated Hlg peak measures it at that headroom.
    let hlg = fixture(HLG);
    match analyze(request(InputFormat::Heif, &hlg)) {
        Err(PixlError::InvalidRequest { field, detail }) => {
            assert_eq!(field, "colour");
            assert!(detail.contains("HLG"), "{detail}");
        }
        other => panic!("expected HLG to need its peak, got {other:?}"),
    }
    let stated = analyze(AnalyzeRequest {
        hdr: Some(HDR),
        ..request(InputFormat::Heif, &hlg)
    })
    .unwrap();
    assert!(stated.space.contains("1.0 = 203 cd/m²"), "{}", stated.space);
    assert!((stated.range_max - 1000.0 / 203.0).abs() < 1e-5);
}

/// The SDR original at the HDR fixtures' geometry, 8-bit RGB: what they were
/// made from, before the transfer function.
fn sdr_reference() -> String {
    let out = scratch("analyze_hdr_reference.png");
    convert(ConvertRequest {
        source: Source::Path(fixture(PNG_SDR)),
        sink: Sink::Path(out.clone()),
        input: InputFormat::Png,
        resize: Resize::Exact {
            width: 1200,
            height: 523,
        },
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::Eight),
            channels: Some(3),
        },
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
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
    })
    .unwrap();
    out
}

#[test]
fn an_hdr_source_is_measured_against_its_reference_white_up_to_its_peak() {
    // With the white the fixtures were made with as 1.0, their linear light
    // is the SDR original's: the same means, the same median, and nothing
    // between SDR white and the peak.
    let sdr = analyze(request(InputFormat::Png, &sdr_reference())).unwrap();
    assert_eq!(sdr.range_max, 1.0);
    let median = |s: &ImageStats| s.luma_percentiles[2].value;
    for name in [PQ, HLG] {
        let stats = analyze(AnalyzeRequest {
            hdr: Some(HDR),
            ..request(InputFormat::Heif, &fixture(name))
        })
        .unwrap();
        assert!(
            (stats.range_max - 1000.0 / 203.0).abs() < 1e-6,
            "{name}: range {}",
            stats.range_max
        );
        assert_eq!(
            stats.space, "linear PixlRGB, 1.0 = 203 cd/m², range 0..4.926",
            "{name}"
        );
        let close = |a: f32, b: f32, what: &str| {
            assert!(
                (a - b).abs() <= 0.01 * b.max(0.05),
                "{name} {what}: {a} against the SDR original's {b}"
            )
        };
        close(stats.luma_mean, sdr.luma_mean, "luma mean");
        for c in 0..3 {
            close(stats.channel_mean[c], sdr.channel_mean[c], "channel mean");
        }
        // The bins are 4.9 times wider here, so the median is good to a bin.
        assert!(
            (median(&stats) - median(&sdr)).abs() < 0.02,
            "{name} median {} against {}",
            median(&stats),
            median(&sdr)
        );
        // Nothing above SDR white: the bins past 1.0 are (all but) empty,
        // and nothing reaches the peak.
        let white_bin = (256.0 / stats.range_max).ceil() as usize;
        let above: u64 = stats.luma_histogram.counts[white_bin + 1..].iter().sum();
        assert!(
            (above as f64) < 1e-3 * stats.pixels_measured as f64,
            "{name}: {above} pixels above SDR white"
        );
        assert!(stats.clipped_high.iter().all(|&f| f == 0.0), "{name}");
    }
}

#[test]
fn a_raw_source_needs_a_raw_mode_to_be_analysed() {
    let path = fixture(RAW);
    let req = request(InputFormat::Raw, &path);
    assert!(matches!(
        analyze(req.clone()),
        Err(PixlError::InvalidRequest { ref field, .. }) if field == "raw"
    ));

    let stats = analyze(AnalyzeRequest {
        raw: Some(RawMode::EmbeddedPreview),
        ..req
    })
    .unwrap();
    assert_eq!(stats.channels, 3);
    assert!(stats.width > 0 && stats.height > 0);
    assert_eq!(sum(&stats.luma_histogram), stats.pixels_measured);
}

#[test]
fn a_scene_frame_is_refused_in_encoded_and_measured_in_linear() {
    // A Scene frame is linear float light: highlights stand above 1.0 and
    // there is no encoding of its own. The graph's working `Measure` has no
    // encoded domain (refused by `measure.domain`); Linear measures it.
    let path = fixture(RAW);
    let scene = RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights: Highlights::Unclipped,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Binned { factor: 4 },
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: SceneDemosaic::Classic,
    };
    let out = scratch("analyze_scene_never.png");
    let err = convert(ConvertRequest {
        raw: Some(scene.clone()),
        measure: Some(Measure {
            at: MeasureAt::Working,
            domain: AnalysisDomain::Encoded,
            bins: 256,
            percentiles: vec![50.0],
            clip_low: 0.0,
            clip_high: 1.0,
            hue_bins: 36,
            stride: 4,
            transparent: TransparentPixels::Exclude,
            noise: false,
            scopes: None,
        }),
        ..to_png(&path, InputFormat::Raw, &out)
    });
    match err {
        Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, "measure.domain"),
        other => panic!("expected a measure.domain refusal, got {other:?}"),
    }
    // Linear measures it (this fixture's own peak stands at its white, so
    // range_max is 1.0 here; the over-white peak is driven synthetically
    // in tests/raw_sensors.rs).
    let stats = analyze(AnalyzeRequest {
        raw: Some(scene),
        stride: 4,
        ..request(InputFormat::Raw, &path)
    })
    .unwrap();
    assert!(stats.space.contains("linear"), "{}", stats.space);
}

// ── Noise and threads ───────────────────────────────────────────────────────

fn scratch(name: &str) -> String {
    let dir = std::env::temp_dir().join("pixl-engine-tests");
    std::fs::create_dir_all(&dir).expect("could not create the scratch directory");
    dir.join(name).to_string_lossy().into_owned()
}

/// Write `img` as an untagged PNG in the scratch directory.
fn write_png(name: &str, img: &Image) -> String {
    let path = scratch(name);
    std::fs::write(&path, encode_png(img)).unwrap();
    path
}

fn image(width: u32, height: u32, channels: u8, depth: Depth, data: Vec<u8>) -> Image {
    Image {
        width,
        height,
        channels,
        depth,
        data,
        meta: Default::default(),
    }
}

/// A 16-bit plane from normalised samples.
fn sixteen(samples: impl Iterator<Item = f32>) -> Vec<u8> {
    samples
        .flat_map(|v| ((v.clamp(0.0, 1.0) * 65535.0).round() as u16).to_ne_bytes())
        .collect()
}

/// The numbers, without the timing, which no run repeats.
fn numbers(mut stats: ImageStats) -> ImageStats {
    stats.analyze_ms = 0;
    stats
}

/// A deterministic Gaussian source (Box–Muller over an LCG).
struct Gauss(u64);

impl Gauss {
    fn uniform(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 + 0.5) / (1u64 << 24) as f32
    }
    fn next(&mut self) -> f32 {
        let u1 = self.uniform().max(1e-7);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
    }
}

/// `Measure` (noise) over a `PixelSource` of linear working samples.
fn measure_samples(
    width: u32,
    height: u32,
    channels: u8,
    samples: Vec<u16>,
    noise: bool,
) -> Result<ImageStats, PixlError> {
    let mut resources = empty_resources();
    resources.pixels.insert(
        "px".into(),
        Arc::new(CallerPixels {
            width,
            height,
            channels,
            samples: PixelSamples::U16(samples),
        }),
    );
    let pixels = Uid(1);
    let measure = Uid(2);
    let graph = Graph {
        nodes: vec![
            Node {
                uid: pixels,
                name: "pixels".into(),
                kind: NodeKind::PixelSource(PixelSource {
                    key: "px".into(),
                    colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
                    range: SignalRange::Full,
                    alpha: match channels {
                        2 | 4 => PixelAlpha::Straight,
                        _ => PixelAlpha::None,
                    },
                }),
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
                        bins: 256,
                        percentiles: vec![0.1, 1.0, 50.0, 99.0, 99.9],
                        clip_low: 0.0,
                        clip_high: 1.0,
                        hue_bins: 36,
                        stride: 1,
                        transparent: TransparentPixels::Exclude,
                        noise,
                        scopes: None,
                    },
                    signal: None,
                }),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: pixels,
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
        threads: pixl_engine::Threads::Scoped(4),
        limits: None,
        cancel: None,
        cache: None,
        resources,
    })
    .map_err(bare_error)?;
    stats_from_report(&report)
}

#[test]
fn noise_on_a_flat_patch_is_measured_as_the_noise_added() {
    let (w, h) = (512u32, 512u32);
    let sigma = 0.02f32;
    let measure = |channels: u8, samples: Vec<u16>| {
        measure_samples(w, h, channels, samples, true)
            .unwrap()
            .noise
            .expect("noise was asked for")
    };
    let within = |got: f32, want: f32| (got - want).abs() / want < 0.15;

    // The same noise on every channel: all of it is luminance.
    let mut g = Gauss(17);
    let grey_noise = (0..w * h)
        .flat_map(|_| {
            let v = ((0.5 + sigma * g.next()).clamp(0.0, 1.0) * 65535.0).round() as u16;
            [v, v, v]
        })
        .collect();
    let n = measure(3, grey_noise);
    assert!(within(n.luminance, sigma), "luminance {}", n.luminance);
    assert_eq!(n.color.len(), 2);
    assert!(n.color.iter().all(|&c| c < sigma * 0.1), "{:?}", n.color);

    // Independent noise per channel: each difference plane carries its
    // share, by the working space's luma weights.
    let mut g = Gauss(23);
    let rgb_noise = (0..w * h * 3)
        .map(|_| ((0.5 + sigma * g.next()).clamp(0.0, 1.0) * 65535.0).round() as u16)
        .collect();
    let n = measure(3, rgb_noise);
    let wts = PIXLRGB_LUMA;
    let l = sigma * wts.iter().map(|w| w * w).sum::<f64>().sqrt() as f32;
    let red = sigma * ((1.0 - wts[0]).powi(2) + wts[1].powi(2) + wts[2].powi(2)).sqrt() as f32;
    let blue = sigma * (wts[0].powi(2) + wts[1].powi(2) + (1.0 - wts[2]).powi(2)).sqrt() as f32;
    assert!(within(n.luminance, l), "luminance {} vs {l}", n.luminance);
    assert!(within(n.color[0], red), "red − L {} vs {red}", n.color[0]);
    assert!(
        within(n.color[1], blue),
        "blue − L {} vs {blue}",
        n.color[1]
    );

    // Grey has one plane and no colour.
    let mut g = Gauss(29);
    let grey = (0..w * h)
        .map(|_| ((0.3 + sigma * g.next()).clamp(0.0, 1.0) * 65535.0).round() as u16)
        .collect();
    let n = measure(1, grey);
    assert!(within(n.luminance, sigma), "grey {}", n.luminance);
    assert!(n.color.is_empty());
}

#[test]
fn the_thread_count_changes_no_statistic() {
    let path = fixture(PNG_SDR);
    // A ramp of 16-bit samples and the fixture; noise and stride 2 exercise
    // the run-splitting paths. (The weights plane is gone with `analyze`.)
    let base = AnalyzeRequest {
        noise: true,
        stride: 2,
        ..request(InputFormat::Png, &path)
    };
    let one = numbers(
        analyze(AnalyzeRequest {
            threads: 1,
            limits: None,
            ..base.clone()
        })
        .unwrap(),
    );
    let seven = numbers(
        analyze(AnalyzeRequest {
            threads: 7,
            limits: None,
            ..base
        })
        .unwrap(),
    );
    assert_eq!(one, seven);
    assert!(one.noise.is_some());

    // And an HDR source through the HDR working space.
    let base = AnalyzeRequest {
        noise: true,
        stride: 2,
        hdr: Some(HDR),
        ..request(InputFormat::Heif, &fixture(PQ))
    };
    let one = numbers(
        analyze(AnalyzeRequest {
            threads: 1,
            limits: None,
            ..base.clone()
        })
        .unwrap(),
    );
    let seven = numbers(
        analyze(AnalyzeRequest {
            threads: 7,
            limits: None,
            ..base
        })
        .unwrap(),
    );
    assert_eq!(one, seven, "PQ in linear light");
}

#[test]
fn an_untagged_grey_image_is_measured_in_linear_light() {
    // An untagged grey PNG is stated sRGB, and its one channel enters linear
    // light through the sRGB curve. This used to fail building the transform.
    let ramp: Vec<u8> = (0..4).flat_map(|_| 0..=255u8).collect();
    let path = write_png(
        "analyze_grey_ramp.png",
        &image(256, 4, 1, Depth::Eight, ramp),
    );
    let stats = analyze(request(InputFormat::Png, &path)).unwrap();
    assert_eq!(stats.space, "linear grey");
    assert_eq!(stats.channels, 1);

    let want = (0..=255u32)
        .map(|v| {
            let v = v as f64 / 255.0;
            if v <= 0.04045 {
                v / 12.92
            } else {
                ((v + 0.055) / 1.055).powf(2.4)
            }
        })
        .sum::<f64>()
        / 256.0;
    assert!(
        (stats.luma_mean as f64 - want).abs() < 1e-3,
        "linear mean {} against the sRGB curve's {want}",
        stats.luma_mean
    );
}

// ── Grey world → the white-balance eyedropper ────────────────────────────────

/// A 16-bit sRGB PNG converted with one white-balance op in linear light.
fn balanced_png(source: &str, out: &str, wb: WhiteBalance) {
    convert(ConvertRequest {
        source: Source::Path(source.to_string()),
        sink: Sink::Path(out.to_string()),
        input: InputFormat::Png,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: Some(3),
        },
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        metadata: MetadataPolicy::strip_all(),
        color: ColorPolicy::Assign {
            to: ColorSpaceRef::Srgb,
        },
        raw: None,
        upscaler: None,
        grade: Some(Grade {
            layers: vec![GradeLayer {
                name: String::new(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: vec![GradeStage {
                    space: GradeSpace::LinearWorking,
                    ops: vec![GradeOp::WhiteBalance(wb)],
                }],
            }],
        }),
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
    })
    .unwrap();
}

fn linear_means(path: &str) -> Vec<f32> {
    analyze(request(InputFormat::Png, path))
        .unwrap()
        .channel_mean
}

#[test]
fn grey_world_means_give_the_balance_that_neutralises_a_cast() {
    // A grey world: neutral patches at many levels, kept below half scale so
    // no cast pushes a channel into the clip.
    let (w, h) = (64u32, 64u32);
    let levels = (0..w * h).map(|i| {
        let v = 0.02 + 0.4 * ((i * 37 % 101) as f32 / 100.0);
        [v, v, v]
    });
    let neutral = write_png(
        "grey_world_neutral.png",
        &image(w, h, 3, Depth::Sixteen, sixteen(levels.flatten())),
    );
    let means = linear_means(&neutral);
    assert!((means[0] - means[2]).abs() < 1e-4 * means[1], "{means:?}");

    // Casts made by the op itself, whose undoing is a white the op can
    // name too (the undoing of a 3200 K correction lies past 25000 K; a
    // scene *lit* at 3200 K is the unit tests' round trip).
    for (kelvin, tint) in [(5000.0f32, 0.0f32), (9000.0, 0.01), (6000.0, -0.02)] {
        // The cast: the whole world adapted as if lit by another white.
        let cast = scratch(&format!("grey_world_cast_{kelvin}.png"));
        balanced_png(
            &neutral,
            &cast,
            WhiteBalance {
                temperature_kelvin: kelvin,
                tint,
            },
        );
        let m = linear_means(&cast);
        assert!(
            (m[0] - m[2]).abs() > 0.02 * m[1],
            "{kelvin} K made no cast: {m:?}"
        );

        // The means of a grey world are its neutral: the eyedropper on them
        // gives the balance that makes them neutral again.
        let wb = white_balance_from_pixel(
            Rgb {
                r: m[0],
                g: m[1],
                b: m[2],
            },
            GradeSpace::LinearWorking,
        )
        .unwrap();
        let fixed = scratch(&format!("grey_world_fixed_{kelvin}.png"));
        balanced_png(&cast, &fixed, wb);
        let back = linear_means(&fixed);
        for c in [0, 2] {
            assert!(
                (back[c] - back[1]).abs() < 1e-3 * back[1],
                "{kelvin} K cast, {wb:?}: means {back:?} are not neutral"
            );
        }
    }
}

// ── Through a lens, and oriented ─────────────────────────────────────────────

/// A plain conversion to a PNG that keeps the source's description.
fn to_png(source: &str, input: InputFormat, out: &str) -> ConvertRequest {
    ConvertRequest {
        source: Source::Path(source.to_string()),
        sink: Sink::Path(out.to_string()),
        input,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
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

fn centred(unit: RadiusUnit) -> LensGeometry {
    LensGeometry {
        centre: Point { x: 0.5, y: 0.5 },
        unit,
    }
}

/// A barrel correction with lateral CA and vignetting: a warp that places
/// the channels apart, and a gain.
fn a_lens(outside: Outside) -> LensCorrection {
    LensCorrection {
        distortion: Some(Distortion {
            model: DistortionModel::Poly3 { k1: -0.03 },
            geometry: centred(RadiusUnit::HalfDiagonal),
            amount: 1.0,
            scale: 1.0,
        }),
        lateral_ca: Some(LateralCa {
            model: LateralCaModel::Scale {
                red: 1.0008,
                blue: 0.9991,
            },
            geometry: centred(RadiusUnit::HalfDiagonal),
            amount: 1.0,
            planes: ChannelPlanes::Frame,
        }),
        vignetting: Some(Vignetting {
            k: vec![0.3, -0.05],
            apply: VignettingApply::Divide,
            at: VignettingAt::Source,
            geometry: centred(RadiusUnit::HalfDiagonal),
            amount: 1.0,
        }),
        outside: Some(outside),
        resampler: Some(Resampler::Lanczos3),
        flat_field: None,
    }
}

/// The numbers alone: no timing (the old lens report is gone with
/// `analyze`).
fn bare(stats: ImageStats) -> ImageStats {
    numbers(stats)
}

fn refusal(r: Result<ImageStats, PixlError>) -> String {
    match r {
        Err(PixlError::InvalidRequest { field, .. }) => field,
        Err(PixlError::Unsupported { operation, .. }) => operation,
        other => panic!("expected a refusal by name, got {other:?}"),
    }
}

fn node_rect(report: &ConvertGraphReport, kind: &str) -> Option<Rect> {
    report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == kind)
        .and_then(|n| n.rect)
}

fn working_knobs(req: &AnalyzeRequest, noise: bool) -> Measure {
    let mut m = knobs(req);
    m.noise = noise;
    m.scopes = None;
    m
}

#[test]
fn analyze_through_a_lens_measures_what_convert_writes() {
    let src = fixture(PNG_SDR);
    for (n, outside) in [Outside::Crop, Outside::Transparent]
        .into_iter()
        .enumerate()
    {
        let lens = a_lens(outside);
        let out = scratch(&format!("analyze_lens_{n}.png"));
        let knobs_req = request(InputFormat::Png, &src);
        let report = convert(ConvertRequest {
            lens: Some(lens.clone()),
            measure: Some(working_knobs(&knobs_req, true)),
            ..to_png(&src, InputFormat::Png, &out)
        })
        .unwrap();
        let frame = node_rect(&report, "LensCorrection").expect("the lens report frame");
        let (fw, fh) = (frame.width, frame.height);
        if outside == Outside::Crop {
            assert!(fw < 3084 && fh < 1344, "the corrected frame is smaller");
        }
        let working = convert_measure_stats(&report);

        // The graph analysis through the lens and the conversion's own
        // working buffer are the same linear frame, statistic for statistic.
        let linear = analyze(AnalyzeRequest {
            lens: Some(lens.clone()),
            noise: true,
            ..request(InputFormat::Png, &src)
        })
        .unwrap();
        assert_eq!((linear.width, linear.height), (fw, fh));
        assert_eq!(bare(linear.clone()), bare(working), "{outside:?}, linear");
        if outside == Outside::Transparent {
            assert!(
                linear.pixels_measured < fw as u64 * fh as u64,
                "the cleared corners are left out"
            );
        }

        // The written file read back through `DecodeFile` is the same frame
        // up to the file's 8-bit rounding.
        let written = analyze(AnalyzeRequest {
            noise: true,
            ..request(InputFormat::Png, &out)
        })
        .unwrap();
        // The file's 8-bit alpha can round a few edge pixels to transparent.
        let diff = (linear.pixels_measured as i64 - written.pixels_measured as i64).abs();
        assert!(
            diff as u64 * 100_000 <= linear.pixels_measured.max(1),
            "{outside:?}: {} vs {} measured pixels",
            linear.pixels_measured,
            written.pixels_measured
        );
        assert!(
            (linear.luma_mean - written.luma_mean).abs() < 2e-3,
            "{outside:?}: {} against {}",
            linear.luma_mean,
            written.luma_mean
        );
        for (x, y) in linear.channel_mean.iter().zip(&written.channel_mean) {
            assert!((x - y).abs() < 2e-3, "{outside:?}: {x} against {y}");
        }
    }
}

#[test]
fn analyze_orients_the_frame_as_convert_does() {
    let src = fixture(PNG_SDR);
    let out = scratch("analyze_oriented.png");
    let framing = Framing {
        orientation: Orientation::Rotate90,
        rotate_degrees: 0.0,
        rotate_resampler: Resampler::Lanczos3,
        transform: None,
        outside: None,
        crop: None,
    };
    let knobs_req = request(InputFormat::Png, &src);
    let report = convert(ConvertRequest {
        framing: Some(framing),
        measure: Some(working_knobs(&knobs_req, false)),
        ..to_png(&src, InputFormat::Png, &out)
    })
    .unwrap();
    let info = probe(Source::Path(out.clone())).unwrap();
    assert_eq!((info.width, info.height), (1344, 3084));
    let working = convert_measure_stats(&report);
    let turned = analyze(AnalyzeRequest {
        orientation: Orientation::Rotate90,
        ..request(InputFormat::Png, &src)
    })
    .unwrap();
    assert_eq!((turned.width, turned.height), (1344, 3084));
    assert_eq!(bare(turned.clone()), bare(working));
    let written = analyze(request(InputFormat::Png, &out)).unwrap();
    assert!(
        (turned.luma_mean - written.luma_mean).abs() < 2e-3,
        "{} vs {}",
        turned.luma_mean,
        written.luma_mean
    );
    for (a, b) in turned.channel_mean.iter().zip(&written.channel_mean) {
        assert!((a - b).abs() < 2e-3, "{a} vs {b}");
    }

    // Oriented and corrected: the lens is the turned frame's.
    let lens = a_lens(Outside::Crop);
    let out = scratch("analyze_oriented_lens.png");
    let report = convert(ConvertRequest {
        framing: Some(framing),
        lens: Some(lens.clone()),
        measure: Some(working_knobs(&knobs_req, false)),
        ..to_png(&src, InputFormat::Png, &out)
    })
    .unwrap();
    let working = convert_measure_stats(&report);
    let through = analyze(AnalyzeRequest {
        orientation: Orientation::Rotate90,
        lens: Some(lens),
        ..request(InputFormat::Png, &src)
    })
    .unwrap();
    assert_eq!(
        (through.width, through.height),
        (working.width, working.height)
    );
    assert_eq!(bare(through), bare(working));
}

#[test]
fn a_lens_in_analyze_on_hdr_at_identity_and_on_any_thread_count() {
    let pq = fixture(PQ);
    let hdr = HdrSignal {
        reference_white_nits: 203.0,
        peak_nits: 1000.0,
    };
    let gain = LensCorrection {
        distortion: None,
        lateral_ca: None,
        vignetting: Some(Vignetting {
            k: vec![0.4],
            apply: VignettingApply::Divide,
            at: VignettingAt::Source,
            geometry: centred(RadiusUnit::HalfDiagonal),
            amount: 1.0,
        }),
        outside: None,
        resampler: None,
        flat_field: None,
    };
    let knobs_req = request(InputFormat::Heif, &pq);
    let report = convert(ConvertRequest {
        lens: Some(gain.clone()),
        hdr: Some(HdrWorking {
            reference_white_nits: hdr.reference_white_nits,
            peak_nits: hdr.peak_nits,
            limit: HdrLimit::Clip,
        }),
        pixel: PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        },
        measure: Some(working_knobs(&knobs_req, false)),
        ..to_png(&pq, InputFormat::Heif, &scratch("analyze_lens_pq.png"))
    })
    .unwrap();
    let working = convert_measure_stats(&report);
    // The graph analysis through the lens at the decoded headroom matches
    // the conversion's working buffer exactly; with `hdr` the analysis
    // spans the stated peak as the old one did.
    let through = analyze(AnalyzeRequest {
        lens: Some(gain.clone()),
        ..knobs_req.clone()
    })
    .unwrap();
    assert_eq!(bare(through), bare(working));
    let peaked = analyze(AnalyzeRequest {
        lens: Some(gain),
        hdr: Some(hdr),
        ..knobs_req.clone()
    })
    .unwrap();
    assert_eq!(
        peaked.space, "linear PixlRGB, 1.0 = 203 cd/m², range 0..4.926",
        "{}",
        peaked.space
    );
    assert!((peaked.range_max - 1000.0 / 203.0).abs() < 1e-5);

    // Identity coefficients: the frame as it was, and the node says so.
    let src = fixture(PNG_SDR);
    let mut identity = a_lens(Outside::Crop);
    identity.distortion.as_mut().unwrap().model = DistortionModel::Poly3 { k1: 0.0 };
    identity.lateral_ca = None;
    identity.vignetting = None;
    let plain = analyze(request(InputFormat::Png, &src)).unwrap();
    let (report, same) = analyze_report(AnalyzeRequest {
        lens: Some(identity),
        ..request(InputFormat::Png, &src)
    })
    .unwrap();
    // An identity correction is a wire: the graph removes the lens node
    // and the frame is the plain one, bit for bit.
    assert!(
        !report.nodes.iter().any(|n| n.kind == "LensCorrection"),
        "an identity lens is a wire"
    );
    assert_eq!(bare(same), bare(plain));

    // Threads.
    let run = |threads| {
        bare(
            analyze(AnalyzeRequest {
                lens: Some(a_lens(Outside::Crop)),
                threads,
                limits: None,
                noise: true,
                ..request(InputFormat::Png, &src)
            })
            .unwrap(),
        )
    };
    assert_eq!(run(1), run(7));
}

#[test]
fn a_lens_in_analyze_is_refused_by_name_where_it_cannot_apply() {
    // No alpha to clear: the lens node reaches its warp without an alpha
    // channel (the old analysis named `lens.outside`; the graph node has no
    // alpha metadata, so the warp's own stage refuses it).
    match analyze(AnalyzeRequest {
        lens: Some(a_lens(Outside::Transparent)),
        ..request(InputFormat::Jpeg, &fixture(JPEG))
    }) {
        Err(PixlError::Grade { stage, detail }) => {
            assert_eq!(stage, "lens");
            assert!(detail.contains("alpha"), "{detail}");
        }
        other => panic!("expected the lens warp's refusal, got {other:?}"),
    }
    // Its own numbers, before a byte is read.
    let mut bad = a_lens(Outside::Crop);
    bad.distortion.as_mut().unwrap().scale = 0.0;
    assert_eq!(
        refusal(analyze(AnalyzeRequest {
            lens: Some(bad),
            ..request(InputFormat::Png, "/nonexistent/never-read.png",)
        })),
        "lens.distortion.scale"
    );
    // Pixels outside under Refuse.
    assert_eq!(
        refusal(analyze(AnalyzeRequest {
            lens: Some(a_lens(Outside::Refuse)),
            ..request(InputFormat::Png, &fixture(PNG_SDR))
        })),
        "lens.outside"
    );
}
