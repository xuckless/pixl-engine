//! A portrait RAW in every call that reads pixels (Pass 6c). A developed RAW
//! is already upright, so each call must see exactly the frame `convert`
//! writes: here each runs on the RAW and on the PNG `convert` wrote of it,
//! and must answer the same. A call that saw the sensor's own landscape
//! frame, or turned the frame a second time, would not. (`segment` is held
//! the same way in `tests/segment.rs`, beside its models.)

use pixl_engine::graph::lower::convert::Written;
use pixl_engine::graph::nodes::pipeline::decode_file::DecodeFile;
use pixl_engine::graph::nodes::pipeline::framing::Framing;
use pixl_engine::graph::nodes::pipeline::image_analysis::{ImageAnalysis, ImageAnalysisKind};
use pixl_engine::graph::nodes::pipeline::raw_decode::{RawDecode, RawFrame};
use pixl_engine::graph::nodes::pipeline::raw_develop::{RawDevelop, RawDevelopMode};
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::{
    Graph, Input, Node, NodeKind, Output, Placement, RenderReport, RenderRequest, RenderSpan,
    Resources, Uid, render,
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

const PORTRAITS: [(&str, u16); 2] = [("nikon_df_portrait.NEF", 6), ("canon_350d_portrait.CR2", 8)];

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

/// The RAW developed into a 16-bit PNG, as `convert` writes it: the frame
/// every other call should see.
fn developed(file: &str) -> (Vec<u8>, u32, u32) {
    let report = pixl_engine::convert(ConvertRequest {
        source: Source::Path(file.into()),
        sink: Sink::Bytes,
        input: InputFormat::Raw,
        resize: Resize::None,
        resampler: Resampler::Lanczos3,
        pixel: PixelSpec::keep(),
        encode: Encode::Png {
            compression: PngCompression::Fast,
            filter: PngFilter::NoFilter,
        },
        metadata: MetadataPolicy::strip_all(),
        colour: ColourPolicy::Assign {
            to: ColourSpaceRef::Srgb,
        },
        raw: Some(DEVELOP),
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
    .unwrap();
    let bytes = match report.written {
        Written::Bytes(b) => b,
        Written::File { path, .. } => std::fs::read(path).unwrap(),
    };
    let info = probe(Source::Bytes(bytes.clone())).unwrap();
    assert_eq!(info.depth, Depth::Sixteen);
    (bytes, info.width, info.height)
}

/// The two ways in: the RAW itself, and the PNG of its developed frame.
#[allow(clippy::large_enum_variant)]
enum Case<'a> {
    Raw { path: &'a str, mode: RawMode },
    Png(Vec<u8>),
}

fn both<'a>(file: &'a str, png: &[u8]) -> [Case<'a>; 2] {
    [
        Case::Raw {
            path: file,
            mode: DEVELOP,
        },
        Case::Png(png.to_vec()),
    ]
}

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

/// Run one graph analysis on the RAW or the written PNG, optionally turning
/// the frame first as the old request's `orientation` did.
fn analysis(
    case: &Case,
    what: ImageAnalysisKind,
    turn: Option<Orientation>,
) -> Result<RenderReport, PixlError> {
    let mut files = HashMap::new();
    let mut nodes = Vec::new();
    let mut next = 1u128;
    let mut uid = || {
        let u = Uid(next);
        next += 1;
        u
    };
    let source = match case {
        Case::Raw { path, mode } => {
            let bytes = std::fs::read(path).unwrap();
            files.insert("src".to_string(), Arc::new(bytes));
            let crop = match mode {
                RawMode::Develop { crop, .. } | RawMode::Scene { crop, .. } => *crop,
                RawMode::EmbeddedPreview => DngCrop::Best,
            };
            let resolution = match mode {
                RawMode::Develop { resolution, .. } | RawMode::Scene { resolution, .. } => {
                    *resolution
                }
                RawMode::EmbeddedPreview => RawResolution::Full,
            };
            let dng_opcodes = match mode {
                RawMode::Develop { dng_opcodes, .. } | RawMode::Scene { dng_opcodes, .. } => {
                    *dng_opcodes
                }
                RawMode::EmbeddedPreview => DngOpcodes::APPLY,
            };
            let decode = uid();
            nodes.push(Node {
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
            });
            let develop = uid();
            nodes.push(Node {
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
            });
            develop
        }
        Case::Png(bytes) => {
            files.insert("src".to_string(), Arc::new(bytes.clone()));
            let decode = uid();
            nodes.push(Node {
                uid: decode,
                name: "decode".into(),
                kind: NodeKind::DecodeFile(DecodeFile {
                    source: FileSource::Key("src".into()),
                    input: InputFormat::Png,
                    // The written PNG is untagged; `analyze` assumed sRGB.
                    colour: SourceColour::Stated {
                        space: ColourSpaceRef::Srgb,
                    },
                    gain_map: None,
                    scale: DecodeScale::Full,
                })
                .into(),
                curves: Vec::new(),
                inputs: Vec::new(),
            });
            decode
        }
    };
    let source = match turn {
        Some(orientation) => {
            let framed = uid();
            nodes.push(Node {
                uid: framed,
                name: "framing".into(),
                kind: NodeKind::Framing(Framing {
                    exif_orientation_reset: false,
                    framing: pixl_engine::Framing {
                        orientation,
                        rotate_degrees: 0.0,
                        rotate_resampler: Resampler::Lanczos3,
                        crop: None,
                        transform: None,
                        outside: None,
                    },
                })
                .into(),
                curves: Vec::new(),
                inputs: vec![Input {
                    port: "image".into(),
                    from: source,
                }],
            });
            framed
        }
        None => source,
    };
    let node = uid();
    nodes.push(Node {
        uid: node,
        name: "analysis".into(),
        kind: NodeKind::ImageAnalysis(ImageAnalysis { analysis: what }).into(),
        curves: Vec::new(),
        inputs: vec![Input {
            port: "image".into(),
            from: source,
        }],
    });
    render(RenderRequest {
        graph: Arc::new(Graph {
            nodes,
            outputs: vec![Output {
                name: "analysis".into(),
                from: node,
            }],
        }),
        outputs: vec!["analysis".into()],
        at: Time::ZERO,
        span: RenderSpan::Instant,
        roi: None,
        scale: Rational { num: 1, den: 1 },
        placement: Placement::Cpu,
        threads: pixl_engine::Threads::Scoped(4),
        limits: None,
        cancel: None,
        cache: None,
        resources: resources(files),
    })
}

fn outcome(r: Result<RenderReport, PixlError>) -> String {
    match r {
        Ok(_) => "ok".to_string(),
        Err(e) => format!("{e}"),
    }
}

fn frame_extent(r: &RenderReport) -> Option<(u32, u32)> {
    // The frame as the analysis reads it: the Framing node's output when
    // the graph turns the frame, else the source's own output rectangle.
    // (Report order is evaluation order, so a plain `find` would stop at
    // RawDevelop, before the Framing that turns its frame.)
    for kind in ["Framing", "RawDevelop", "DecodeFile"] {
        if let Some(rect) = r.nodes.iter().find(|n| n.kind == kind).and_then(|n| n.rect) {
            return Some((rect.width, rect.height));
        }
    }
    None
}

#[test]
fn a_portrait_raw_is_the_frame_convert_writes_in_every_call() {
    for (name, orientation) in PORTRAITS {
        let file = raws(name);
        let info = probe(Source::Path(file.clone())).unwrap();
        assert_eq!(
            (info.orientation, info.exif_orientation),
            (Some(1), Some(orientation))
        );
        let (png, w, h) = developed(&file);
        assert!(h > w, "{name}: {w}×{h} is upright");
        assert!(info.height > info.width, "{name}: probe reports it upright");

        // Every analysis graph sees the same pixels: whether it answers or
        // refuses, the RAW and its written PNG agree.
        let cases = both(&file, &png);

        // suggest_heal_source, on the frame as it stands and turned again
        // by the request's own orientation.
        for turn in [Orientation::Normal, Orientation::Rotate90] {
            let run = |case| {
                analysis(
                    case,
                    ImageAnalysisKind::HealSource {
                        shape: SpotShape::Circle {
                            centre: Point { x: 0.35, y: 0.6 },
                            radius: 0.02,
                        },
                        feather: Feather::NONE,
                        refine: None,
                        score: HealSourceScore::Texture,
                    },
                    (turn != Orientation::Normal).then_some(turn),
                )
            };
            let [a, b] = [outcome(run(&cases[0])), outcome(run(&cases[1]))];
            assert_eq!(a, b, "{name} {turn:?}: suggest_heal_source");
            assert_eq!(a, "ok", "{name} {turn:?}: heal source answers");
            let want = if turn == Orientation::Normal {
                (w, h)
            } else {
                (h, w)
            };
            let ok = analysis(
                &cases[0],
                ImageAnalysisKind::HealSource {
                    shape: SpotShape::Circle {
                        centre: Point { x: 0.35, y: 0.6 },
                        radius: 0.02,
                    },
                    feather: Feather::NONE,
                    refine: None,
                    score: HealSourceScore::Texture,
                },
                (turn != Orientation::Normal).then_some(turn),
            )
            .unwrap();
            let got = frame_extent(&ok).or_else(|| {
                ok.nodes
                    .iter()
                    .find(|n| n.kind == "RawDecode")
                    .and_then(|n| n.rect)
                    .map(|r| (r.width, r.height))
            });
            assert_eq!(got, Some(want), "{name} {turn:?}");
        }

        // suggest_lateral_ca, measured about the upright frame's centre.
        let run = |case| {
            analysis(
                case,
                ImageAnalysisKind::LateralCa {
                    geometry: LensGeometry {
                        centre: Point { x: 0.5, y: 0.5 },
                        unit: RadiusUnit::HalfDiagonal,
                    },
                    model: LateralCaFit::Scale,
                    planes: ChannelPlanes::Frame,
                },
                None,
            )
        };
        let [a, b] = [outcome(run(&cases[0])), outcome(run(&cases[1]))];
        assert_eq!(a, b, "{name}: suggest_lateral_ca");

        // suggest_upright: the same lines, or the same refusal.
        let run = |case| {
            analysis(
                case,
                ImageAnalysisKind::Upright {
                    mode: UprightMode::Level,
                    focal: 0.8,
                },
                None,
            )
        };
        let (ra, rb) = (run(&cases[0]), run(&cases[1]));
        let [a, b] = [outcome(ra), outcome(rb)];
        assert_eq!(a, b, "{name}: suggest_upright");
        eprintln!("{name}: {w}×{h}, every analysis agrees with the written frame");
    }
}
