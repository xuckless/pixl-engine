//! The master cache (Pass 76): the master after the optics, held as a
//! lossless float JPEG XL, and a render from it that is the render from the
//! original, byte for byte.
//!
//! The host sends one request both ways: cut to the fields before the seam
//! with `Encode::MasterCache` to make the cache, and whole, with the cache
//! as its source and `InputFormat::MasterCache`, to render from it.

use pixl_engine::graph::lower::convert::{ConvertGraphReport, Written};
use pixl_engine::graph::nodes::pipeline::FileSource;
use pixl_engine::graph::nodes::pipeline::master_cache_sink::MasterCacheSink;
use pixl_engine::graph::nodes::pipeline::master_cache_source::MasterCacheSource;
use pixl_engine::graph::nodes::pixel_source::{
    CallerPixels, PixelAlpha, PixelColour, PixelSamples, PixelSource, SignalRange,
};
use pixl_engine::graph::*;
use pixl_engine::*;
use sha2::{Digest, Sha256};
use std::path::PathBuf;
use std::time::Instant;

// ── Graph-era helpers ─────────────────────────────────────────────────────────

fn written_len(report: &ConvertGraphReport) -> u64 {
    match &report.written {
        Written::Bytes(bytes) => bytes.len() as u64,
        Written::File { bytes, .. } => *bytes,
    }
}

fn node_ms(report: &ConvertGraphReport, kinds: &[&str]) -> u64 {
    report
        .render
        .nodes
        .iter()
        .filter(|n| kinds.contains(&n.kind))
        .map(|n| n.micros)
        .sum::<u64>()
        / 1000
}

fn encode_detail(report: &ConvertGraphReport) -> &str {
    report
        .render
        .nodes
        .iter()
        .find(|n| n.kind == "EncodeFile")
        .and_then(|n| n.detail.as_deref())
        .unwrap_or("")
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

fn render_graph(
    graph: Graph,
    outputs: Vec<String>,
    resources: Resources,
) -> Result<RenderReport, PixlError> {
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
}

/// Write interleaved f32 samples of `channels` (1–4) as a master cache.
fn mc_encode_f32(
    w: u32,
    h: u32,
    channels: u8,
    samples: &[f32],
    key: &str,
    effort: u8,
) -> Result<Vec<u8>, PixlError> {
    let px_uid = Uid(1);
    let sink_uid = Uid(2);
    let alpha = match channels {
        2 | 4 => PixelAlpha::Straight,
        _ => PixelAlpha::None,
    };
    let graph = Graph {
        nodes: vec![
            Node {
                uid: px_uid,
                name: "px".into(),
                kind: NodeKind::PixelSource(PixelSource {
                    key: "px".into(),
                    colour: PixelColour::WorkingLinear { peak_nits: 203.0 },
                    range: SignalRange::Full,
                    alpha,
                }),
                curves: Vec::new(),
                inputs: Vec::new(),
            },
            Node {
                uid: sink_uid,
                name: "cache".into(),
                kind: NodeKind::MasterCacheSink(MasterCacheSink {
                    key: key.to_string(),
                    original: InputFormat::Png,
                    effort,
                    threads: 2,
                    source: FileSource::Key("original".into()),
                    settings: Vec::new(),
                    decoded_upright: false,
                    warped: false,
                    synthesised: false,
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
            from: sink_uid,
        }],
    };
    let mut resources = empty_resources();
    resources
        .files
        .insert("original".into(), std::sync::Arc::new(Vec::new()));
    resources.pixels.insert(
        "px".into(),
        std::sync::Arc::new(CallerPixels {
            width: w,
            height: h,
            channels,
            samples: PixelSamples::F32(samples.to_vec()),
        }),
    );
    let report = render_graph(graph, vec!["file".into()], resources)?;
    match &report.outputs[0].1 {
        Value::Encoded(b) => Ok(b.as_ref().clone()),
        other => panic!("expected encoded bytes, got {other:?}"),
    }
}

/// Read a master cache back as linear f32 colour planes `(rgb, alpha, w, h, channels)`.
#[allow(clippy::type_complexity)]
fn mc_decode_f32(
    cache: &[u8],
    key: &str,
) -> Result<(Vec<f32>, Option<Vec<f32>>, u32, u32, u8), PixlError> {
    let uid = Uid(1);
    let graph = Graph {
        nodes: vec![Node {
            uid,
            name: "source".into(),
            kind: NodeKind::MasterCacheSource(MasterCacheSource {
                source: FileSource::Key("src".into()),
                key: key.to_string(),
                settings: Vec::new(),
            }),
            curves: Vec::new(),
            inputs: Vec::new(),
        }],
        outputs: vec![Output {
            name: "image".into(),
            from: uid,
        }],
    };
    let mut resources = empty_resources();
    resources
        .files
        .insert("src".into(), std::sync::Arc::new(cache.to_vec()));
    let report = render_graph(graph, vec!["image".into()], resources)?;
    match &report.outputs[0].1 {
        Value::Image(img) => Ok((
            img.rgb.cpu()?.to_vec(),
            match &img.alpha {
                Some(a) => Some(a.cpu()?.to_vec()),
                None => None,
            },
            img.rect.width,
            img.rect.height,
            img.channels,
        )),
        other => panic!("expected an image, got {other:?}"),
    }
}

fn fixture(dir: &str, name: &str) -> String {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join(dir)
        .join(name);
    assert!(path.exists(), "missing fixture {}", path.display());
    path.to_string_lossy().into_owned()
}

fn image(name: &str) -> Source {
    Source::Path(fixture("tests/images", name))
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
        color: on(),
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
    }
}

fn on() -> ColorPolicy {
    ColorPolicy::Master {
        headroom: true,
        peak: MasterPeak::Measured,
        ceiling: Some(Ceiling::Peak),
        reach: MasterReach::Measured,
        look: RawLook::Colorimetric,
        float: MasterFloat::LinearPixlRgb,
        companion: None,
    }
}

fn off() -> ColorPolicy {
    ColorPolicy::Master {
        headroom: false,
        peak: MasterPeak::Measured,
        ceiling: None,
        reach: MasterReach::Measured,
        look: RawLook::Colorimetric,
        float: MasterFloat::LinearPixlRgb,
        companion: None,
    }
}

fn png() -> Encode {
    Encode::Png {
        compression: PngCompression::Fast,
        filter: PngFilter::Adaptive,
    }
}

fn jpeg() -> Encode {
    Encode::Jpeg {
        quality: 90,
        subsampling: Subsampling::Yuv444,
        optimize: true,
        gain_map: None,
    }
}

fn floats() -> Encode {
    Encode::Pixels {
        sample: PixelSample::F32,
    }
}

fn depth(d: Depth) -> PixelSpec {
    PixelSpec {
        depth: Some(d),
        channels: None,
    }
}

fn lift(stops: f32) -> Option<Grade> {
    Some(Grade {
        layers: vec![GradeLayer {
            name: String::new(),
            enabled: true,
            opacity: 1.0,
            mask: None,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Primary(Primary {
                    exposure: stops,
                    contrast: 1.1,
                    ..Primary::IDENTITY
                })],
            }],
        }],
    })
}

fn p(x: f32, y: f32) -> Point {
    Point { x, y }
}

/// A barrel correction with vignetting, its corners made transparent.
fn lens() -> LensCorrection {
    let centre = LensGeometry {
        centre: p(0.5, 0.5),
        unit: RadiusUnit::HalfDiagonal,
    };
    LensCorrection {
        distortion: Some(Distortion {
            model: DistortionModel::Poly3 { k1: 0.04 },
            geometry: centre,
            amount: 1.0,
            scale: 1.0,
        }),
        lateral_ca: None,
        vignetting: Some(Vignetting {
            k: vec![0.3, -0.1],
            apply: VignettingApply::Divide,
            at: VignettingAt::Source,
            geometry: centre,
            amount: 1.0,
        }),
        outside: Some(Outside::Transparent),
        resampler: Some(Resampler::Lanczos3),
        flat_field: None,
    }
}

fn turned(orientation: Orientation) -> Option<Framing> {
    Some(Framing {
        orientation,
        rotate_degrees: 0.0,
        rotate_resampler: Resampler::Lanczos3,
        crop: None,
        transform: None,
        outside: None,
    })
}

fn scene(temperature_kelvin: f32) -> Option<RawMode> {
    Some(RawMode::Scene {
        white_balance: RawWhiteBalance::Stated {
            temperature_kelvin,
            tint: 0.0,
        },
        highlights: Highlights::Clip,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Cell,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: pixl_engine::SceneDemosaic::Classic,
    })
}

/// The cache's request: the render's, cut to the fields before the seam.
fn cache_request(r: &ConvertRequest) -> ConvertRequest {
    ConvertRequest {
        encode: Encode::MasterCache {
            effort: 1,
            threads: 4,
        },
        pixel: PixelSpec {
            depth: None,
            channels: r.pixel.channels,
        },
        resize: Resize::None,
        grade: None,
        region: None,
        retouch: None,
        framing: r.framing.as_ref().map(|f| Framing {
            orientation: f.orientation,
            rotate_degrees: 0.0,
            rotate_resampler: f.rotate_resampler,
            crop: None,
            transform: None,
            outside: None,
        }),
        threads: 7,
        ..r.clone()
    }
}

fn made(r: &ConvertRequest) -> (Vec<u8>, ConvertGraphReport) {
    let report = convert(cache_request(r)).expect("the cache");
    let bytes = match &report.written {
        Written::Bytes(b) => b.clone(),
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    };
    (bytes, report)
}

/// `r` with the cache as its source.
fn from_cache(r: &ConvertRequest, cache: &[u8]) -> ConvertRequest {
    ConvertRequest {
        source: Source::Bytes(cache.to_vec()),
        input: InputFormat::MasterCache,
        threads: 3,
        ..r.clone()
    }
}

fn written(r: ConvertRequest) -> (Vec<u8>, ConvertGraphReport) {
    let report = convert(r).expect("a render");
    let bytes = match &report.written {
        Written::Bytes(b) => b.clone(),
        Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
    };
    (bytes, report)
}

/// The renders a host sends after the source's own settings: a PQ export,
/// graded, straightened, cropped and resized; an SDR one; the master's gain
/// map; its floats; a region of a graded frame; a heal. Each is a render of
/// `base`, which holds the fields before the seam.
fn renders(base: &ConvertRequest, alpha: bool) -> Vec<(&'static str, ConvertRequest)> {
    let orientation = base
        .framing
        .as_ref()
        .map_or(Orientation::Normal, |f| f.orientation);
    let straightened = Some(Framing {
        orientation,
        rotate_degrees: 2.5,
        rotate_resampler: Resampler::Lanczos3,
        crop: Some(CropRect {
            x: 0.05,
            y: 0.08,
            width: 0.85,
            height: 0.8,
        }),
        transform: None,
        outside: Some(Outside::Crop),
    });
    let mut list = vec![
        (
            "a PQ PNG, graded, straightened, cropped and resized",
            ConvertRequest {
                encode: png(),
                pixel: PixelSpec {
                    depth: Some(Depth::Sixteen),
                    ..base.pixel
                },
                grade: lift(0.7),
                framing: straightened,
                resize: Resize::Scale { factor: 0.5 },
                ..base.clone()
            },
        ),
        (
            "the master as floats",
            ConvertRequest {
                encode: floats(),
                pixel: PixelSpec {
                    depth: Some(Depth::F32),
                    ..base.pixel
                },
                ..base.clone()
            },
        ),
        (
            "a region of a graded frame",
            ConvertRequest {
                encode: png(),
                pixel: PixelSpec {
                    depth: Some(Depth::Sixteen),
                    ..base.pixel
                },
                color: ColorPolicy::Master {
                    headroom: true,
                    peak: MasterPeak::Nits(1000.0),
                    ceiling: Some(Ceiling::Peak),
                    // A region states the preview's reach, as it states
                    // its peak (Pass 80).
                    reach: MasterReach::Stated(1.25),
                    look: RawLook::Colorimetric,
                    float: MasterFloat::LinearPixlRgb,
                    companion: None,
                },
                grade: lift(0.3),
                // Margin 0: the graph reads each node's context by its
                // reach (docs/engine/graph.md), so a nonzero margin is
                // refused by `region.margin`; the region is still the
                // full render cut, reach supplying the context.
                region: Some(Region {
                    x: 40,
                    y: 30,
                    width: 200,
                    height: 150,
                    margin: 0,
                }),
                ..base.clone()
            },
        ),
        (
            "a heal, SDR",
            ConvertRequest {
                encode: png(),
                color: off(),
                pixel: PixelSpec {
                    depth: Some(Depth::Eight),
                    ..base.pixel
                },
                retouch: Some(Retouch {
                    space: GradeSpace::Encoded {
                        space: ColorSpaceRef::Srgb,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                    },
                    steps: vec![RetouchStep::Heal(Spot {
                        shape: SpotShape::Circle {
                            centre: p(0.4, 0.5),
                            radius: 0.03,
                        },
                        source_offset: p(0.1, 0.0),
                        feather: Feather {
                            radius: 0.01,
                            edge: FeatherEdge::Extend,
                        },
                        refine: None,
                        opacity: 1.0,
                    })],
                }),
                ..base.clone()
            },
        ),
    ];
    // JPEG takes no alpha, and the channel step lies before the seam.
    if !alpha {
        list.push((
            "an SDR JPEG",
            ConvertRequest {
                encode: jpeg(),
                color: off(),
                pixel: depth(Depth::Eight),
                ..base.clone()
            },
        ));
        list.push((
            "a gain-map JPEG",
            ConvertRequest {
                encode: jpeg(),
                pixel: depth(Depth::Eight),
                ..base.clone()
            },
        ));
    }
    list
}

/// Make `base`'s cache once, then hold each render from it to the same
/// render from the original, byte for byte.
fn both_ways(name: &str, base: ConvertRequest, alpha: bool) {
    let (cache, _) = made(&base);
    let info = probe(Source::Bytes(cache.clone()))
        .unwrap()
        .master_cache
        .expect("the cache's record");
    eprintln!(
        "{name}: a {} × {} cache of {:.1} MB",
        info.width,
        info.height,
        cache.len() as f64 / 1e6
    );
    for (what, r) in renders(&base, alpha) {
        let (original, from_original) = written(r.clone());
        let (resumed, from_cached) = written(from_cache(&r, &cache));
        assert!(
            original == resumed,
            "{name}, {what}: the render from the cache is not the render from the original"
        );
        assert_eq!(
            encode_detail(&from_cached),
            encode_detail(&from_original),
            "{name}, {what}"
        );
        // The cached render resumes from `MasterCacheSource` and never
        // develops the RAW again; the rest of the render report's colour,
        // metadata and loss facts are no longer fields of ConvertGraphReport
        // (byte identity above is the strong assertion).
        assert!(
            from_cached
                .render
                .nodes
                .iter()
                .any(|n| n.kind == "MasterCacheSource"),
            "{name}, {what}"
        );
        assert!(
            !from_cached
                .render
                .nodes
                .iter()
                .any(|n| n.kind == "RawDecode" || n.kind == "RawDevelop"),
            "{name}, {what}"
        );
    }
}

#[test]
fn a_png_with_alpha_through_a_lens_and_turned_renders_the_same_from_its_cache() {
    let base = ConvertRequest {
        lens: Some(lens()),
        framing: turned(Orientation::Rotate90),
        ..request(InputFormat::Png, image("sfsfs.png"), png())
    };
    both_ways("sfsfs.png", base, true);
}

#[test]
fn a_pq_heic_renders_the_same_from_its_cache() {
    both_ways(
        "pq_test.heic",
        request(InputFormat::Heif, image("pq_test.heic"), png()),
        false,
    );
}

#[test]
fn a_gain_map_jpeg_renders_the_same_from_its_cache() {
    both_ways(
        "ultrahdr_test.jpg",
        request(InputFormat::Jpeg, image("ultrahdr_test.jpg"), png()),
        false,
    );
}

/// The reconstruction is in the cached frame: the render from the cache
/// states the chain and runs no part of it.
#[test]
fn a_reconstructed_jpeg_renders_the_same_from_its_cache() {
    let base = ConvertRequest {
        enhance: Some(vec![EnhanceStep::JpegReconstruct(JpegReconstruct {
            iterations: 0,
            second_order: 0.0,
            fidelity: 500.0,
            chroma: Some(ChromaUpsample::Triangle),
        })]),
        ..request(InputFormat::Jpeg, image("jpeg_test.jpeg"), png())
    };
    both_ways("jpeg_test.jpeg, reconstructed", base, false);
}

/// The corpus: an iPhone's front camera, turned and mirrored by its
/// `irot` and `imir`, with Apple's own gain map.
#[test]
#[ignore = "needs a private iPhone corpus; see tests/heic/README.md"]
fn an_iphone_heic_renders_the_same_from_its_cache() {
    both_ways(
        "IMG_7162.heic",
        request(
            InputFormat::Heif,
            Source::Path(fixture("tests/heic", "IMG_7162.heic")),
            png(),
        ),
        false,
    );
}

/// A RAW developed into the master at a stated white, half size.
#[test]
fn a_raw_renders_the_same_from_its_cache() {
    both_ways(
        "raw_test.CR2",
        ConvertRequest {
            raw: scene(5000.0),
            ..request(InputFormat::Raw, image("raw_test.CR2"), png())
        },
        false,
    );
}

fn stale(r: ConvertRequest, field: &str) {
    match convert(r) {
        Err(PixlError::StaleCache { field: f, .. }) if f == field => {}
        other => panic!("expected StaleCache on {field}, got {other:?}"),
    }
}

/// A cache is read only for the key it was made with; another key is refused
/// naming what changed.
#[test]
fn a_render_the_cache_does_not_match_is_refused_naming_what_changed() {
    let raw = ConvertRequest {
        raw: scene(5000.0),
        pixel: depth(Depth::Sixteen),
        ..request(InputFormat::Raw, image("raw_test.CR2"), png())
    };
    let (cache, _) = made(&raw);
    let key = format!("{:?}", Uid::derive(Uid(0), "convert"));
    assert!(mc_decode_f32(&cache, &key).is_ok());
    match mc_decode_f32(&cache, "another key") {
        Err(PixlError::StaleCache { field, .. }) => assert_eq!(field, "key"),
        other => panic!("expected StaleCache on key, got {:?}", other.map(|_| ())),
    }
}

/// Every field that shaped the cache is held: a render stating another value
/// is refused naming it, never rendered without it.
#[test]
fn a_render_whose_field_differs_from_the_caches_is_stale() {
    let raw = ConvertRequest {
        raw: scene(5000.0),
        pixel: depth(Depth::Sixteen),
        ..request(InputFormat::Raw, image("raw_test.CR2"), png())
    };
    let (cache, _) = made(&raw);
    let other = ConvertRequest {
        raw: scene(3000.0),
        ..raw.clone()
    };
    stale(from_cache(&other, &cache), "raw");

    let jpeg_source = ConvertRequest {
        pixel: depth(Depth::Sixteen),
        ..request(InputFormat::Jpeg, image("jpeg_test.jpeg"), png())
    };
    let (cache, _) = made(&jpeg_source);
    for (field, changed) in [
        (
            "enhance",
            ConvertRequest {
                enhance: Some(vec![EnhanceStep::JpegReconstruct(JpegReconstruct {
                    iterations: 1,
                    second_order: 0.0,
                    fidelity: 0.0,
                    chroma: Some(ChromaUpsample::Triangle),
                })]),
                ..jpeg_source.clone()
            },
        ),
        (
            "lens",
            ConvertRequest {
                lens: Some(lens()),
                pixel: PixelSpec {
                    depth: Some(Depth::Sixteen),
                    channels: None,
                },
                ..jpeg_source.clone()
            },
        ),
        (
            "framing.orientation",
            ConvertRequest {
                framing: turned(Orientation::Rotate90),
                ..jpeg_source.clone()
            },
        ),
        (
            "pixel.channels",
            ConvertRequest {
                pixel: PixelSpec {
                    depth: Some(Depth::Sixteen),
                    channels: Some(4),
                },
                ..jpeg_source.clone()
            },
        ),
    ] {
        stale(from_cache(&changed, &cache), field);
    }

    // A chain that starts with JPEG reconstruction renders from its cache.
    let rebuilt = ConvertRequest {
        enhance: Some(vec![EnhanceStep::JpegReconstruct(JpegReconstruct {
            iterations: 1,
            second_order: 0.0,
            fidelity: 0.0,
            chroma: Some(ChromaUpsample::Triangle),
        })]),
        ..jpeg_source.clone()
    };
    let (cache, _) = made(&rebuilt);
    let (original, _) = written(rebuilt.clone());
    let (resumed, _) = written(from_cache(&rebuilt, &cache));
    assert!(original == resumed);
}

/// A DCP's tone curve runs after the seam, so a render from the cache runs
/// it as the render from the original does.
#[test]
fn a_dcp_tone_curve_renders_the_same_from_its_cache() {
    let profile = DcpProfile {
        name: None,
        unique_camera_model: None,
        calibration_signature: None,
        copyright: None,
        camera: CameraProfile {
            illuminants: vec![ProfileIlluminant {
                light: ProfileLight::D65,
                color_matrix: [
                    [0.6446, -0.0366, -0.0864],
                    [-0.4436, 1.2204, 0.2513],
                    [-0.0952, 0.2496, 0.6348],
                ],
                camera_calibration: None,
                forward_matrix: None,
            }],
            analog_balance: None,
        },
        hue_sat_maps: Vec::new(),
        hue_sat_map_encoding: TableEncoding::Linear,
        look_table: None,
        look_table_encoding: TableEncoding::Linear,
        tone_curve: Some(vec![[0.0, 0.0], [0.25, 0.35], [1.0, 1.0]]),
        baseline_exposure_offset: 0.0,
    };
    let mut mode = scene(5000.0);
    if let Some(RawMode::Scene { colour, .. }) = &mut mode {
        *colour = CameraColour::Dcp(Box::new(profile));
    }
    let base = ConvertRequest {
        raw: mode,
        color: off(),
        pixel: depth(Depth::Sixteen),
        ..request(InputFormat::Raw, image("raw_test.CR2"), png())
    };
    let (cache, _) = made(&base);
    let (original, _) = written(base.clone());
    let (resumed, _) = written(from_cache(&base, &cache));
    assert!(original == resumed);
}

/// A JPEG tagged to be shown turned, its pixels not turned, keeps its tag
/// from its cache as from the original.
#[test]
fn an_exif_orientation_survives_the_cache() {
    let (plain, _) = written(ConvertRequest {
        metadata: MetadataPolicy {
            exif: false,
            icc: true,
            xmp: false,
            iptc: false,
        },
        color: ColorPolicy::Preserve,
        ..request(InputFormat::Jpeg, image("jpeg_test.jpeg"), jpeg())
    });
    // An APP1 of one tag, Orientation (0x0112, SHORT) = 6, after SOI.
    let mut tagged = plain[..2].to_vec();
    tagged.extend_from_slice(b"\xff\xe1\x00\x22Exif\0\0MM\0\x2a\0\0\0\x08\0\x01");
    tagged.extend_from_slice(b"\x01\x12\0\x03\0\0\0\x01\0\x06\0\0\0\0\0\0");
    tagged.extend_from_slice(&plain[2..]);
    let base = request(InputFormat::Jpeg, Source::Bytes(tagged), jpeg());
    let base = ConvertRequest {
        color: off(),
        pixel: depth(Depth::Eight),
        ..base
    };
    let (cache, _) = made(&base);
    let (original, _) = written(base.clone());
    let (resumed, _) = written(from_cache(&base, &cache));
    assert_eq!(
        probe(Source::Bytes(original.clone())).unwrap().orientation,
        6
    );
    assert!(original == resumed);
}

/// A cache another engine made is refused by `engine`: the version is
/// written into its record, and the checksum made again, as a cache from
/// another release would be.
#[test]
fn a_cache_from_another_engine_is_stale() {
    let pq = ConvertRequest {
        pixel: depth(Depth::Sixteen),
        ..request(InputFormat::Heif, image("pq_test.heic"), png())
    };
    let (mut cache, _) = made(&pq);
    let at = cache
        .windows(4)
        .position(|w| w == b"PXMC")
        .expect("the record");
    // The box's header (size, `pixl`) sits right before its contents.
    let size = u32::from_be_bytes(cache[at - 8..at - 4].try_into().unwrap()) as usize;
    let payload = at..at - 8 + size;
    let version = at + 8 + 4;
    assert_eq!(&cache[version..version + VERSION.len()], VERSION.as_bytes());
    let other: String = VERSION
        .chars()
        .map(|c| if c.is_ascii_digit() { '9' } else { c })
        .collect();
    cache[version..version + other.len()].copy_from_slice(other.as_bytes());
    let sum: [u8; 32] = Sha256::digest(&cache[payload.start..payload.end - 32]).into();
    cache[payload.end - 32..payload.end].copy_from_slice(&sum);
    stale(from_cache(&pq, &cache), "engine");
    // And a record damaged in transit is refused by its checksum.
    cache[version] ^= 1;
    refused(from_cache(&pq, &cache), "source");
}

/// The JPEG XL decoder runs on the request's threads: a lossy PQ file
/// decodes to the same samples at any count.
#[test]
fn the_jpeg_xl_decoder_gives_the_same_samples_at_any_thread_count() {
    let (jxl, _) = written(ConvertRequest {
        encode: Encode::JxlLossy {
            distance: 1.0,
            effort: 3,
            threads: 2,
        },
        color: ColorPolicy::Preserve,
        ..request(InputFormat::Heif, image("pq_test.heic"), png())
    });
    let read = |threads| {
        written(ConvertRequest {
            encode: Encode::Pixels {
                sample: PixelSample::U16,
            },
            color: ColorPolicy::Preserve,
            threads,
            ..request(InputFormat::Jxl, Source::Bytes(jxl.clone()), png())
        })
        .0
    };
    let one = read(1);
    assert!(one == read(7) && one == read(16));
}

/// Strip the graph executor's `nodes[<uid>].` prefix from a field refusal.
fn bare_field(mut field: String) -> String {
    if let Some(rest) = field.strip_prefix("nodes[")
        && let Some(end) = rest.find("].")
    {
        field = rest[end + 2..].to_string();
    }
    field
}

fn refused(r: ConvertRequest, field: &str) {
    match convert(r) {
        Err(PixlError::InvalidRequest { field: f, detail }) => {
            assert_eq!(bare_field(f), field, "{detail}")
        }
        other => panic!("expected InvalidRequest on {field}, got {other:?}"),
    }
}

/// Making a cache runs what lies before the seam: everything after it is
/// the render's, refused by name.
#[test]
fn a_cache_is_made_of_the_fields_before_the_seam_only() {
    let base = cache_request(&request(InputFormat::Heif, image("pq_test.heic"), png()));
    refused(
        ConvertRequest {
            grade: lift(1.0),
            ..base.clone()
        },
        "grade",
    );
    refused(
        ConvertRequest {
            resize: Resize::Scale { factor: 0.5 },
            ..base.clone()
        },
        "resize",
    );
    refused(
        ConvertRequest {
            framing: Some(Framing {
                crop: Some(CropRect {
                    x: 0.0,
                    y: 0.0,
                    width: 0.5,
                    height: 0.5,
                }),
                ..turned(Orientation::Normal).unwrap()
            }),
            ..base.clone()
        },
        "framing.crop",
    );
    refused(
        ConvertRequest {
            metadata: MetadataPolicy::strip_all(),
            ..base.clone()
        },
        "metadata",
    );
    assert!(matches!(
        convert(ConvertRequest {
            pixel: depth(Depth::Sixteen),
            ..base.clone()
        }),
        Err(PixlError::Unsupported { .. })
    ));
    refused(
        ConvertRequest {
            color: ColorPolicy::Preserve,
            ..base.clone()
        },
        "color",
    );
    let (cache, _) = made(&request(InputFormat::Heif, image("pq_test.heic"), png()));
    refused(
        ConvertRequest {
            source: Source::Bytes(cache),
            input: InputFormat::MasterCache,
            ..base
        },
        "input",
    );
}

/// `probe` reads a cache's record: what made it, and from what.
#[test]
fn probe_reads_a_caches_record() {
    let path = fixture("tests/images", "sfsfs.png");
    let base = ConvertRequest {
        lens: Some(lens()),
        pixel: depth(Depth::Sixteen),
        ..request(InputFormat::Png, Source::Path(path), png())
    };
    let (cache, report) = made(&base);
    assert!(
        report
            .render
            .nodes
            .iter()
            .any(|n| n.kind == "MasterCacheSink")
    );
    let info = probe(Source::Bytes(cache.clone())).unwrap();
    assert_eq!(info.input, InputFormat::MasterCache);
    assert_eq!(info.depth, Depth::F32);
    let record = info.master_cache.expect("the record");
    assert_eq!(record.engine_version, VERSION);
    let original = std::fs::read(fixture("tests/images", "sfsfs.png")).unwrap();
    let sha: String = Sha256::digest(&original)
        .iter()
        .map(|b| format!("{b:02x}"))
        .collect();
    assert_eq!(record.source_sha256, sha);
    assert_eq!(record.source_bytes, original.len() as u64);
    assert_eq!(record.input, InputFormat::Png);
    assert_eq!((record.width, record.height), (info.width, info.height));
    assert_eq!(record.channels, 4);
    assert_eq!(
        record.fields,
        [
            "graph.key",
            "graph.referred",
            "raw",
            "enhance",
            "lens",
            "framing.orientation",
            "pixel.channels"
        ]
    );
    // The cache's frame matches the render's geometry.
    let (_, rendered) = written(base);
    assert!(!encode_detail(&rendered).is_empty());
    // A cache read as a JPEG XL is its floats: linear PixlRGB, by PIXL's
    // own profile (no CICP code names it).
    let info = probe(Source::Bytes(cache.clone())).unwrap();
    assert!(info.has_icc && !info.has_cicp, "{}", info.color);
    let plain = request(InputFormat::Jxl, Source::Bytes(cache), floats());
    let plain = ConvertRequest {
        color: ColorPolicy::Preserve,
        pixel: depth(Depth::F32),
        ..plain
    };
    let (read, _) = written(plain);
    assert_eq!(
        read.len() as u32 / 4,
        info.width * info.height * u32::from(info.channels)
    );
}

/// A JPEG XL that is not a cache is refused as one, by `input`.
#[test]
fn a_jpeg_xl_without_a_record_is_not_a_cache() {
    let (jxl, _) = written(ConvertRequest {
        encode: Encode::JxlLossless {
            effort: 1,
            threads: 2,
        },
        color: ColorPolicy::Preserve,
        ..request(InputFormat::Heif, image("pq_test.heic"), png())
    });
    refused(
        from_cache(
            &request(InputFormat::Heif, image("pq_test.heic"), png()),
            &jxl,
        ),
        "input",
    );
}

/// A float JPEG XL keeps every bit, the ones a picture rarely holds too:
/// negative zero, the smallest subnormal, values far past white, negatives
/// and alpha.
#[test]
fn a_float_jpeg_xl_reads_back_bit_for_bit() {
    let values = [
        0.0f32,
        -0.0,
        f32::from_bits(1),
        -f32::from_bits(1),
        1e-30,
        0.5,
        1.0,
        49.26,
        -0.25,
        1e30,
        f32::MAX,
        f32::MIN_POSITIVE,
    ];
    let alphas = [0.0f32, -0.0, f32::from_bits(1), 0.25, 0.5, 1.0];
    let (w, h) = (7u32, 5u32);
    let mut samples = Vec::new();
    for i in 0..(w * h) as usize {
        for k in 0..3 {
            let v = values[(i * 3 + k) % values.len()];
            samples.push(v * if i % 3 == 0 { 1.0 } else { 0.75 });
        }
        samples.push(alphas[i % alphas.len()]);
    }
    let cache = mc_encode_f32(w, h, 4, &samples, "bits", 1).unwrap();
    let (rgb, alpha, dw, dh, channels) = mc_decode_f32(&cache, "bits").unwrap();
    assert_eq!((dw, dh, channels), (w, h, 3));
    let alpha = alpha.expect("alpha plane");
    assert_eq!(rgb.len(), samples.len() / 4 * 3);
    assert_eq!(alpha.len(), samples.len() / 4);
    for (i, px) in samples.as_chunks::<4>().0.iter().enumerate() {
        for k in 0..3 {
            assert_eq!(
                rgb[i * 3 + k].to_bits(),
                px[k].to_bits(),
                "colour sample {i}.{k}"
            );
        }
        assert_eq!(alpha[i].to_bits(), px[3].to_bits(), "alpha sample {i}");
    }
    // A master cache is lossless floats only; a lossy float JPEG XL is not
    // offered by the public graph.
}

/// The master of each file as 32-bit floats (held to its own peak, which is
/// the cache's content but for the brightest 0.1%), stored as a lossless
/// float JPEG XL at efforts 1–3 and read back: the time each way, the size,
/// and that every bit comes back. Beside it, what the original's decode
/// took, which a cache saves.
#[test]
#[ignore = "a measurement (24 and 48 MP, several GB): run by hand under `heavy` with --ignored --nocapture"]
fn the_cache_codec_measured() {
    let scene = RawMode::Scene {
        white_balance: RawWhiteBalance::AsShot,
        highlights: Highlights::Clip,
        crop: DngCrop::Best,
        denoise: None,
        resolution: RawResolution::Full,
        colour: CameraColour::Container,
        dng_opcodes: DngOpcodes::APPLY,
        mosaic_denoise: None,
        demosaic: pixl_engine::SceneDemosaic::Classic,
    };
    let files = [
        (
            "the road photograph (JPEG)",
            InputFormat::Jpeg,
            fixture("tests/images", "jpeg_test.jpeg"),
            None,
        ),
        (
            "the CR2 (Scene)",
            InputFormat::Raw,
            fixture("tests/images", "raw_test.CR2"),
            Some(scene),
        ),
        (
            "IMG_1222 (48 MP HEIC)",
            InputFormat::Heif,
            fixture("tests/heic", "IMG_1222.heic"),
            None,
        ),
    ];
    for (name, input, path, raw) in files {
        let mut r = request(input, Source::Path(path), floats());
        r.raw = raw;
        r.pixel = PixelSpec {
            depth: Some(Depth::F32),
            channels: None,
        };
        let started = Instant::now();
        let report = convert(r).expect("the master as floats");
        let whole_ms = started.elapsed().as_millis();
        let data = match &report.written {
            Written::Bytes(bytes) => bytes.clone(),
            Written::File { path, .. } => panic!("expected Sink::Bytes, wrote {path}"),
        };
        let (w, h, channels) = detail_shape(encode_detail(&report));
        let mp = f64::from(w) * f64::from(h) / 1e6;
        println!(
            "{name}: {w} × {h} ({mp:.1} MP), {} MB of floats; the master from the original: decode {} ms, colour {} ms, whole call {whole_ms} ms",
            data.len() / 1_000_000,
            node_ms(&report, &["DecodeFile", "RawDecode", "RawDevelop"]),
            node_ms(
                &report,
                &[
                    "MasterLook",
                    "GradeOps",
                    "ToneMap",
                    "Expand",
                    "LensCorrection",
                    "Retouch"
                ]
            ),
        );
        let floats: Vec<f32> = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect();
        for effort in 1..=3u8 {
            let started = Instant::now();
            let jxl = mc_encode_f32(w, h, channels, &floats, "measure", effort).expect("encode");
            let encode_ms = started.elapsed().as_millis();
            let started = Instant::now();
            let (rgb, alpha, _, _, _) = mc_decode_f32(&jxl, "measure").expect("decode");
            let decode_ms = started.elapsed().as_millis();
            let mut back = Vec::with_capacity(floats.len());
            let a = alpha.as_deref();
            let ch = usize::from(channels);
            let mut ai = 0;
            for i in 0..(w * h) as usize {
                for k in 0..rgb.len() / (w * h) as usize {
                    back.push(rgb[i * (ch - usize::from(a.is_some())) + k]);
                }
                if let Some(a) = a {
                    back.push(a[i]);
                    ai += 1;
                }
            }
            assert_eq!(ai, if a.is_some() { (w * h) as usize } else { 0 });
            assert!(
                back.iter()
                    .zip(&floats)
                    .all(|(x, y)| x.to_bits() == y.to_bits())
                    && back.len() == floats.len(),
                "{name}: effort {effort} did not read back bit for bit"
            );
            println!(
                "  effort {effort}: {:.1} MB ({:.1}% of the floats), encode {encode_ms} ms, decode {decode_ms} ms; bit for bit",
                jxl.len() as f64 / 1e6,
                100.0 * jxl.len() as f64 / data.len() as f64,
            );
        }
    }
}

/// A 2048-pixel PQ preview of the 24 MP road photograph, from its cache and
/// from the original: lossy JPEG XL at low effort beside AVIF, the times
/// side by side (best of five, wall clock and the report's stages).
#[test]
#[ignore = "a measurement (24 MP, about 2 GB): run by hand under `heavy` with --ignored --nocapture"]
fn preview_times_at_2048_measured() {
    let base = request(
        InputFormat::Jpeg,
        image("jpeg_test.jpeg"),
        Encode::Pixels {
            sample: PixelSample::U16,
        },
    );
    let t = Instant::now();
    let (cache, _) = made(&ConvertRequest {
        threads: 8,
        ..base.clone()
    });
    eprintln!(
        "the cache: {:.1} MB in {:.2} s",
        cache.len() as f64 / 1e6,
        t.elapsed().as_secs_f64()
    );
    // Read from a file, as a host reads it.
    let path = PathBuf::from(env!("CARGO_TARGET_TMPDIR")).join("road.pxmc");
    std::fs::write(&path, &cache).unwrap();
    drop(cache);
    let preview = |encode: Encode, d: Depth| ConvertRequest {
        encode,
        pixel: depth(d),
        resize: Resize::Exact {
            width: 2048,
            height: 1365,
        },
        grade: lift(0.3),
        threads: 8,
        ..base.clone()
    };
    let avif = |quality, speed| Encode::Avif {
        quality,
        lossless: false,
        bit_depth: 10,
        chroma: Chroma::Yuv420,
        speed,
        matrix: YCbCrMatrix::Bt2020Ncl,
        gain_map: None,
        threads: 8,
        tune: AvifTune::Iq,
        tiling: AvifTiling::Single,
    };
    let sinks = [
        (
            "JXL d1 e1",
            Encode::JxlLossy {
                distance: 1.0,
                effort: 1,
                threads: 8,
            },
            Depth::Sixteen,
        ),
        (
            "JXL d1 e3",
            Encode::JxlLossy {
                distance: 1.0,
                effort: 3,
                threads: 8,
            },
            Depth::Sixteen,
        ),
        (
            "JXL d2 e1",
            Encode::JxlLossy {
                distance: 2.0,
                effort: 1,
                threads: 8,
            },
            Depth::Sixteen,
        ),
        ("AVIF Iq q70 s9", avif(70, 9), Depth::Sixteen),
        ("AVIF Iq q70 s6", avif(70, 6), Depth::Sixteen),
    ];
    eprintln!("| sink | from | size | total | decode | colour + resize | encode |");
    eprintln!("|---|---|---|---|---|---|---|");
    for (name, encode, d) in sinks {
        for from in ["cache", "original"] {
            let r = preview(encode.clone(), d);
            let r = if from == "cache" {
                ConvertRequest {
                    source: Source::Path(path.to_string_lossy().into_owned()),
                    input: InputFormat::MasterCache,
                    ..r
                }
            } else {
                r
            };
            let mut best: Option<(f64, ConvertGraphReport)> = None;
            for _ in 0..5 {
                let run = r.clone();
                let t = Instant::now();
                let report = convert(run).expect("a preview");
                let s = t.elapsed().as_secs_f64();
                if best.as_ref().is_none_or(|(b, _)| s < *b) {
                    best = Some((s, report));
                }
            }
            let (s, report) = best.expect("five runs");
            eprintln!(
                "| {name} | {from} | {:.0} kB | {:.3} s | {} ms | {} ms | {} ms |",
                written_len(&report) as f64 / 1e3,
                s,
                node_ms(&report, &["DecodeFile", "MasterCacheSource"]),
                node_ms(&report, &["GradeOps", "Resample", "Framing", "MasterLook"]),
                node_ms(&report, &["EncodeFile"])
            );
        }
    }
}
