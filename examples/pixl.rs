//! A CLI over the engine, for looking at real output by hand.
//!
//! This is deliberately thin: it parses flags into a `ConvertRequest` or a small
//! graph pipeline and prints the graph's reports. Every default lives here, in
//! the caller, because the engine has none.

use pixl_engine::*;

use std::collections::HashMap;
use std::sync::Arc;

use pixl_engine::graph::lower::convert::Written;
use pixl_engine::graph::nodes::pipeline::decode_file::{DecodeFile, SourceGainMap};
use pixl_engine::graph::nodes::pipeline::framing::Framing as FramingNode;
use pixl_engine::graph::nodes::pipeline::headroom_ceiling::HeadroomCeiling;
use pixl_engine::graph::nodes::pipeline::image_analysis::{
    ImageAnalysis as ImageAnalysisNode, ImageAnalysisKind,
};
use pixl_engine::graph::nodes::pipeline::lens_correction::LensCorrection as LensNode;
use pixl_engine::graph::nodes::pipeline::mask_measure::{
    DepthEdges, MaskMeasure as MaskMeasureNode,
};
use pixl_engine::graph::nodes::pipeline::measure::Measure as MeasureNode;
use pixl_engine::graph::nodes::pipeline::prompt_segment::PromptSegment as PromptSegmentNode;
use pixl_engine::graph::nodes::pipeline::raw_decode::{RawDecode, RawFrame};
use pixl_engine::graph::nodes::pipeline::raw_develop::{
    RawDevelop as RawDevelopNode, RawDevelopMode,
};
use pixl_engine::graph::nodes::pipeline::raw_embedded_preview::RawEmbeddedPreview;
use pixl_engine::graph::nodes::pipeline::{DecodeScale, FileSource, SourceColour};
use pixl_engine::graph::nodes::planes::mask_raster::MaskRaster;
use pixl_engine::graph::nodes::solid::Solid;
use pixl_engine::graph::{
    ColourState, EvalCx, Graph, Input, Inputs, Node, NodeKind, Op, Output,
    Placement as GraphPlacement, PlanCx, PluginNode, PluginOp, PortSpec, Reach, Rect, Referred,
    RenderReport, RenderRequest, RenderSpan, Resources, Uid, Value, ValueType, render,
};

/// The denoise reach this CLI sends when none is given: a fraction of the
/// shorter side (the engine has no default; HR-0.18 states Playroom's).
const DENOISE_REACH: f32 = 0.03;

/// The CLI's copy of the graph's 27 Photoshop blend modes, in menu order.
const BLEND_MODES: [BlendMode; 27] = [
    BlendMode::Normal,
    BlendMode::Dissolve,
    BlendMode::Darken,
    BlendMode::Multiply,
    BlendMode::ColorBurn,
    BlendMode::LinearBurn,
    BlendMode::DarkerColor,
    BlendMode::Lighten,
    BlendMode::Screen,
    BlendMode::ColorDodge,
    BlendMode::Add,
    BlendMode::LighterColor,
    BlendMode::Overlay,
    BlendMode::SoftLight,
    BlendMode::HardLight,
    BlendMode::VividLight,
    BlendMode::LinearLight,
    BlendMode::PinLight,
    BlendMode::HardMix,
    BlendMode::Difference,
    BlendMode::Exclusion,
    BlendMode::Subtract,
    BlendMode::Divide,
    BlendMode::Hue,
    BlendMode::Saturation,
    BlendMode::Color,
    BlendMode::Luminosity,
];

/// A small graph builder for the CLI's source-decode → orientation → lens
/// → analysis pipelines. One UID per node, minted here; no node keeps state.
struct GraphBuilder {
    nodes: Vec<Node>,
    next: u128,
    files: HashMap<String, Arc<Vec<u8>>>,
}

impl GraphBuilder {
    fn new() -> Self {
        GraphBuilder {
            nodes: Vec::new(),
            next: 1,
            files: HashMap::new(),
        }
    }

    fn add(&mut self, name: &str, kind: NodeKind, inputs: &[(&str, Uid)]) -> Uid {
        let uid = Uid(self.next);
        self.next += 1;
        self.nodes.push(Node {
            uid,
            name: name.into(),
            kind,
            curves: Vec::new(),
            inputs: inputs
                .iter()
                .map(|(port, from)| Input {
                    port: (*port).into(),
                    from: *from,
                })
                .collect(),
        });
        uid
    }

    fn file(&mut self, source: &Source) -> FileSource {
        match source {
            Source::Path(p) => FileSource::Path(p.clone()),
            Source::Bytes(b) => {
                self.files.insert("source".into(), Arc::new(b.clone()));
                FileSource::Key("source".into())
            }
        }
    }

    #[expect(clippy::too_many_arguments)]
    fn source(
        &mut self,
        source: &Source,
        input: InputFormat,
        raw: Option<&RawMode>,
        gain_map: Option<&GainMapMode>,
        orientation: Orientation,
        lens: Option<&LensCorrection>,
        hdr: Option<&HdrWorking>,
    ) -> Result<(Uid, Option<SourceInfo>), PixlError> {
        let probe_source = source.clone();
        let file = self.file(source);
        let mut info = None;
        let mut cur = match (raw, input) {
            (Some(RawMode::EmbeddedPreview), InputFormat::Raw) => self.add(
                "source",
                NodeKind::RawEmbeddedPreview(RawEmbeddedPreview {
                    source: file,
                    colour: SourceColour::Embedded,
                    scale: DecodeScale::Full,
                }),
                &[],
            ),
            (
                Some(RawMode::Develop {
                    scaling,
                    demosaic,
                    white_balance,
                    calibrate,
                    srgb_gamma,
                    crop,
                    resolution,
                    colour,
                    dng_opcodes,
                    ..
                }),
                InputFormat::Raw,
            ) => {
                let decode = self.add(
                    "raw/decode",
                    NodeKind::RawDecode(RawDecode {
                        source: file,
                        dng_opcodes: *dng_opcodes,
                        frame: RawFrame {
                            crop: *crop,
                            resolution: *resolution,
                            upright: true,
                        },
                    }),
                    &[],
                );
                self.add(
                    "raw/develop",
                    NodeKind::RawDevelop(RawDevelopNode {
                        mode: RawDevelopMode::Clamped {
                            scaling: *scaling,
                            demosaic: *demosaic,
                            white_balance: *white_balance,
                            calibrate: *calibrate,
                            srgb_gamma: *srgb_gamma,
                            colour: colour.clone(),
                        },
                        colour: SourceColour::Embedded,
                    }),
                    &[("mosaic", decode)],
                )
            }
            (
                Some(RawMode::Scene {
                    white_balance,
                    highlights,
                    crop,
                    denoise,
                    resolution,
                    colour,
                    dng_opcodes,
                    demosaic,
                    ..
                }),
                InputFormat::Raw,
            ) => {
                let decode = self.add(
                    "raw/decode",
                    NodeKind::RawDecode(RawDecode {
                        source: file,
                        dng_opcodes: *dng_opcodes,
                        frame: RawFrame {
                            crop: *crop,
                            resolution: *resolution,
                            upright: true,
                        },
                    }),
                    &[],
                );
                self.add(
                    "raw/develop",
                    NodeKind::RawDevelop(RawDevelopNode {
                        mode: RawDevelopMode::Scene {
                            white_balance: *white_balance,
                            highlights: *highlights,
                            denoise: *denoise,
                            colour: colour.clone(),
                            demosaic: demosaic.clone(),
                        },
                        colour: SourceColour::Embedded,
                    }),
                    &[("mosaic", decode)],
                )
            }
            (Some(_), _) => {
                return Err(PixlError::invalid_public(
                    "raw",
                    format!("a RAW mode reads InputFormat::Raw, not {input:?}"),
                ));
            }
            (None, InputFormat::Raw) => {
                return Err(PixlError::invalid_public(
                    "raw",
                    "a RAW source needs its mode",
                ));
            }
            (None, input) => {
                let p = probe(probe_source)?;
                let colour = if p.transfer == SignalTransfer::Hlg {
                    match hdr {
                        Some(h) => SourceColour::Hlg {
                            display_peak_nits: h.peak_nits,
                        },
                        None => SourceColour::Embedded,
                    }
                } else if p.has_icc || p.has_cicp {
                    SourceColour::Embedded
                } else {
                    SourceColour::Stated {
                        space: ColorSpaceRef::Srgb,
                    }
                };
                let gain_map = gain_map.map(|m| match m {
                    GainMapMode::Base => SourceGainMap::Base,
                    GainMapMode::Apply { headroom_stops, .. } => SourceGainMap::Apply {
                        headroom_stops: *headroom_stops,
                    },
                });
                info = Some(p);
                self.add(
                    "source",
                    NodeKind::DecodeFile(DecodeFile {
                        source: file,
                        input,
                        colour,
                        gain_map,
                        scale: DecodeScale::Full,
                    }),
                    &[],
                )
            }
        };
        if orientation != Orientation::Normal {
            cur = self.add(
                "framing",
                NodeKind::Framing(FramingNode {
                    exif_orientation_reset: false,
                    framing: Framing {
                        orientation,
                        rotate_degrees: 0.0,
                        rotate_resampler: Resampler::Lanczos3,
                        crop: None,
                        transform: None,
                        outside: None,
                    },
                }),
                &[("image", cur)],
            );
        }
        if let Some(lens) = lens {
            let channels = match &info {
                Some(i) if matches!(i.channels, 1 | 2) => 1,
                _ => 3,
            };
            cur = self.add(
                "lens",
                NodeKind::LensCorrection(LensNode {
                    lens: lens.clone(),
                    channels,
                }),
                &[("image", cur)],
            );
        }
        Ok((cur, info))
    }

    fn render(
        self,
        out_name: &str,
        out_uid: Uid,
        threads: u32,
        limits: Option<Limits>,
        sessions: Vec<Arc<ModelSession>>,
        plugins: HashMap<String, Arc<dyn PluginOp>>,
    ) -> Result<RenderReport, PixlError> {
        render(RenderRequest {
            graph: Graph {
                nodes: self.nodes,
                outputs: vec![Output {
                    name: out_name.into(),
                    from: out_uid,
                }],
            },
            outputs: vec![out_name.into()],
            at: Time::ZERO,
            span: RenderSpan::Instant,
            roi: None,
            scale: Rational { num: 1, den: 1 },
            placement: GraphPlacement::Cpu,
            threads: pixl_engine::Threads::Scoped(threads),
            limits,
            cancel: None,
            cache: None,
            resources: Resources {
                stills: HashMap::new(),
                plugins,
                frame_sources: HashMap::new(),
                audio_sources: HashMap::new(),
                files: self.files,
                model_sessions: sessions,
                fonts: HashMap::new(),
                gpu_frames: HashMap::new(),
                meshes: HashMap::new(),
                pixels: HashMap::new(),
            },
        })
    }
}

fn measurement_from<T: Clone + Send + Sync + 'static>(
    report: &RenderReport,
    name: &str,
) -> Result<T, PixlError> {
    match report
        .outputs
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v)
    {
        Some(Value::Measurement(m)) => {
            m.downcast_ref::<T>()
                .cloned()
                .ok_or_else(|| PixlError::Invariant {
                    stage: "example".into(),
                    detail: format!("the {name} output is not the expected measurement"),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "example".into(),
            detail: format!("no {name} measurement: {other:?}"),
        }),
    }
}

fn embedding_from(report: &RenderReport, name: &str) -> Result<Arc<PromptEmbedding>, PixlError> {
    match report
        .outputs
        .iter()
        .find(|(n, _)| n == name)
        .map(|(_, v)| v)
    {
        Some(Value::Measurement(m)) => {
            Arc::clone(m)
                .downcast::<PromptEmbedding>()
                .map_err(|_| PixlError::Invariant {
                    stage: "example".into(),
                    detail: format!("the {name} output is not a PromptEmbedding"),
                })
        }
        other => Err(PixlError::Invariant {
            stage: "example".into(),
            detail: format!("no {name} measurement: {other:?}"),
        }),
    }
}

fn develop_or_preview(args: &[String], input: InputFormat) -> Result<Option<RawMode>, PixlError> {
    Ok(match (input, flag(args, "--raw")) {
        (InputFormat::Raw, Some("preview")) => Some(RawMode::EmbeddedPreview),
        (InputFormat::Raw, _) => Some(RawMode::Develop {
            scaling: true,
            demosaic: true,
            white_balance: true,
            calibrate: true,
            srgb_gamma: true,
            crop: DngCrop::Best,
            resolution: raw_resolution(args),
            colour: CameraColour::Container,
            dng_opcodes: dng_opcodes(args)?,
        }),
        _ => None,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let result = match args.first().map(String::as_str) {
        Some("probe") => run_probe(&args[1..]),
        Some("suggest") => run_suggest(&args[1..]),
        Some("benchmark") => run_benchmark(&args[1..]),
        Some("segment") => run_segment(&args[1..]),
        Some("faces") => run_faces(&args[1..]),
        Some("embed") => run_embed(&args[1..]),
        Some("prompt") => run_prompt(&args[1..]),
        Some("upright") => run_upright(&args[1..]),
        Some("lateral-ca") => run_lateral_ca(&args[1..]),
        Some("dng-lens") => run_dng_lens(&args[1..]),
        Some("heal-source") => run_heal_source(&args[1..]),
        Some("analyze") => run_analyze(&args[1..]),
        Some("measure-mask") => run_measure_mask(&args[1..]),
        Some("convert") => run_convert(&args[1..]),
        _ => {
            usage();
            std::process::exit(2);
        }
    };
    if let Err(e) = result {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}

fn usage() {
    eprintln!(
        "\
pixl probe <path> [--profile-json]          --profile-json: a RAW's camera profile as JSON,
                                             for --raw-colour
pixl suggest <path> [--threads <n>]          the Encode that would match the source's own
pixl analyze <path> [--stride n] [--bins n] [--linear] [--hdr-white 203 [--hdr-peak n]]
             [--raw develop|scene|preview] [--gain-map base|apply:<stops>:<pq|hlg>]
             [--orientation <1-8>] [--lens-* …] [--threads n]
                                             the graph Measure (linear working PixlRGB): histograms,
                                             percentiles, clipping, hue and grey-world gains
pixl measure-mask <mask.png> [--threshold t] [--compare <png>[@t]]... [--tolerance d]
             [--depth <png> [--edge-percentile p] [--edge-tolerance k]] [--threads n]
                                             a 16-bit mask's shape, IoU and boundary F against
                                             each --compare, and how its edges sit on depth
pixl benchmark <model.onnx>... --ai-runtime <lib> [--ai-provider p]... [--size <px>] [--repeats n]
               [--ai-in <name>] [--ai-threads n] [--declared | --shape <name>=<d>x<d>…]...
               [--condition <v>|<name>=<v>]...
                                             load time, first/median run and peak memory per model
                                             × provider, at a <px>² synthetic image (default 256)
pixl faces <in> --input <fmt> --ai-model <yunet.onnx> --ai-runtime <lib> [--grid 640]
           [--score 0.9] [--nms 0.3] [--top-k 5000] [--max-faces 64] [--region x,y,w,h]
           [--landmarks <face_landmarks.onnx> [--crop-scale 1.5] [--blendshapes <bs.onnx>]]
                                             faces, their keypoints, landmarks, outlines and
                                             blendshapes (YuNet, Face Mesh v2)
pixl segment <in> <out-prefix> --input <fmt> --ai-model <m.onnx> --ai-runtime <lib> [options]
               one 16-bit PNG per plane, <out-prefix>-<name>.png. The defaults are rembg's
               U²-Net session: --ai-in input.1 --imagenet --scale-max --size 320x320 (stretch)
               --resampler lanczos3 --out-tensor 1959 --activation minmax --plane 0:subject
  --size <w>x<h> | --longest <n>[:<multiple>]   the grid; --letterbox centre|topleft [--fill r,g,b]
  --mean r,g,b --std r,g,b | --imagenet | --unit   the input tensor's normalisation
  --scale-max | --scale-unit                       divide by the image's maximum, or not
  --activation none|sigmoid|softmax|minmax  --plane <index>:<name> (repeatable)
  --quantity coverage|depth|disparity   what the planes measure (default coverage)
  --guided <radius>:<epsilon> | --upsample <kernel>  how planes reach the frame (default bilinear)
  --plane-refine <spec>  then snap each plane to the frame's edges, in --mask-refine's syntax
  --orientation <1-8>  --ai-provider p  --ai-threads n  --threads n
  --bounds <t>                               print each plane's box at that threshold
  --plane-longest <n>                        planes at that longer side (the frame's aspect)
  --region x,y,w,h                           show the model only that rectangle (0 outside it)
pixl embed <in> <out.emb> --input <fmt> --encoder <m.onnx> --ai-runtime <lib> [options]
               a prompt segmenter's embedding of the frame (SAM 2.1's by default: 1024²
               stretched, bilinear, ImageNet, outputs high_res_feats_0,high_res_feats_1,image_embed)
  --size <w>x<h>  --embed-tensors a,b,c  --guide (keep the frame's luminance for --guided)
  --orientation <1-8>  --raw develop|preview  --lens-* …  --ai-provider p  --ai-threads n  --threads n
pixl prompt <in.emb> <out-prefix> --decoder <d.onnx> --ai-runtime <lib> [options]
               candidate masks for a box and clicks: <out-prefix>-c<k>.png and .logits (f32 LE)
  --rect x,y,w,h  --point x,y[,bg] (repeatable)   fractions of the frame
  --mask <file.logits>      a previous answer's logits, to refine it
  --candidates all|best|<k> (default best)  --activation sigmoid|none  --bounds <t>
  --guided <radius>:<epsilon> | --upsample <kernel>  --encoder-sha <hex> (default: the embedding's)
  --repeat <n>              decode n times on one loaded session and print each time
  --plane-longest <n>       planes at that longer side (a live preview's mask)
pixl upright <in> --input <fmt> [--mode level|vertical|full] [--focal <f>] [--orientation <1-8>]
             [--raw develop|preview] [--lens-* …] [--threads n]
                                             the perspective correction the picture's lines suggest
                                             (--mode full, --focal 1: a 43 mm-equivalent lens)
pixl lateral-ca <in> --input <fmt> --planes frame|camera [--model scale|poly3]
             [--orientation <1-8>] [--raw develop|scene|preview] [--threads n]
                                             red's and blue's radial shift from green, fitted
                                             about the frame's centre (r = 1 at half the diagonal;
                                             a developed RAW measured in the camera's planes)
pixl dng-lens <in.dng> [--raw develop|scene] [--raw-half] [--dng-opcodes a,b]
                                             OpcodeList3 as the LensCorrection for that develop;
                                             convert takes it as --lens-dng [--lens-outside …]
pixl heal-source <in> --input <fmt> --spot <cx,cy,r> [--feather f] [--texture] [--orientation <1-8>]
             [--raw develop|preview] [--lens-* …] [--threads n]
                                             where a clone (or, with --texture, a heal) of that
                                             disc could copy from
pixl convert <in> <out> --input <fmt> --encode <enc> [options]

  --input    jpeg | png | heif | jxl | tiff | webp | raw
             master-cache (resume from a cache: send the original's other flags)
  --encode   jxl-lossy | jxl-lossless | jxl-repack | jpeg-from-jxl
             jpeg | png | avif | tiff | webp | dng
             linear-dng (the rendered frame as LinearRaw: --uncompressed, --deflate
               (floats) or lossless JPEG (16-bit, --predictor); needs a linear output,
               e.g. --raw scene, or --raw develop --raw-off gamma)
             pixels (raw samples, --sample u8|u16|f16|f32; the layout is printed)
             master-cache (the master after the optics, as lossless float JXL;
               --master on|off, and only the flags before the seam: --raw, --lens-*,
               --orientation, --channels; --effort 1 is the measured choice)

  --quality <1-100>      lossy quality (jpeg, avif, webp)
  --distance <0-25>      jxl butteraugli distance; 0 is lossless
  --effort <1-9>         jxl effort: density for time, not quality
  --speed <0-10>         avif speed: 0 slowest/smallest
  --matrix <m>           avif: 601 | 709 | 2020 | identity (default 601);
                         identity needs --chroma 444, and with --lossless is exact
  --method <0-6>         webp method: 0 fastest, 6 smallest
  --bit-depth <8|10|12>  avif bits per channel
  --chroma <420|422|444> avif chroma sampling
  --subsampling <420|422|444>  jpeg chroma sampling (420)
  --lossless             avif/webp lossless mode
  --threads <n>          threads for the pixel work and the jxl encoder (default: every core)
  --limits <px>,<side>   refuse a picture past <px> pixels or <side> on a side, from its header
                         (every command that decodes takes it; no cap by default)
  --scale <f>            resize by a factor
  --exact <w> <h>        resize to exact dimensions
  --resampler <r>        nearest | bilinear | catmullrom | lanczos3 | ai
  --ai-model <path>      ONNX super-resolution model (with --resampler ai)
  --ai-runtime <path>    libonnxruntime.dylib / .so / onnxruntime.dll
  --ai-provider <p>      cpu | coreml | cuda[:N] | directml[:N]
  --ai-scale <2|3|4>     the factor the model was trained at
  --ai-tile <px>         tile edge in source pixels; --ai-overlap <px> context
  --ai-multiple <n>      pad tiles to a multiple of n (a model that pixel-unshuffles: 2 or 4)
  --ai-fixed <w>x<h>     the model takes exactly this size (instead of --ai-tile)
  --ai-in/--ai-out <n>   tensor names (default input / output)
  --ai-layout nhwc       --ai-order bgr   --ai-f16   (default NCHW, RGB, f32, 0–1)
  --ai-threads <n>       intra-op threads for the session
  --ai-spin on|off       whether ONNX Runtime's intra-op workers spin after a run
                         (SessionSpec.intra_op_spinning; off lets an idle host sleep) (off)
  --ai-arena on|off      ONNX Runtime's CPU memory arena (SessionSpec.cpu_arena); off
                         frees each run's working memory at once (on)
  --ai-then <kernel>     resample the model's output when the target is not ×scale
  --ai-alpha <mode>      model | nearest | bilinear | catmullrom | lanczos3
  --linear               accepted for compatibility: the graph resamples in linear light
  --reconstruct <n>      rebuild a JPEG from its DCT coefficients, n solver iterations
                         (0 = the exact float decode); pair with --depth 16
  --second-order <a>     the reconstruction's second-order weight (default 0.5 here)
  --fidelity <m>         how hard coefficients hold to their interval's centre (default 500 here)
  --recon-chroma <m>     triangle | guided:<radius>:<epsilon> (required for subsampled chroma)
  --restore <model>      a ×1 model step before the grade (denoise, deblur, artifacts), CPU, with
                         --ai-runtime; --restore-strength, --restore-tile/-overlap/-multiple (256/32/8),
                         --restore-in/-out tensor names, --restore-sigma <v> or
                         --restore-measured <gain> for a noise-level 4th channel (DRUNet)
  --pre-upscale <model>  a ×s model step before the grade (--pre-upscale-scale, -tile,
                         -overlap, -multiple); masks, crops and --scale see the enlarged frame
  --depth <8|16|32>      explicit output sample depth (32 = float, TIFF only)
  --channels <1-4>       explicit output channel count
  --color <space>        convert to srgb | p3 | adobergb | rec2020 | pixlrgb (10 bits or more) | lineargb |
                         linear-pixlrgb | grey
                         (pq | hlg with --expand, --tonemap or --assign: the Rec.2100 spaces)
  --assign <space>       re-tag as that space without converting pixels
  --intent <i>           perceptual | relative | saturation | absolute
  --master <h>           the master (built-in HDR path): off (SDR out, highlights rolled
                         into white) | on:peak | on:<ceiling cd/m²> | on:display:<W>,<P> (a
                         display's SDR white and peak: the ceiling 203·P/W) (HDR out: PQ in
                         JXL/PNG, a base and a gain map in AVIF/JPEG, the master as floats
                         into --depth f32 or --pixels f16/f32: --master-float pixlrgb (the
                         default here) | p3, extended linear Display P3, 1.0 = SDR white,
                         for a canvas or EDR); --master-companion <px> also makes the
                         SDR companion at that longest side (8-bit Display P3, with the
                         --resampler kernel; the report states it); --master-peak <n> states the
                         picture's peak in cd/m² instead of measuring it (needed by --region);
                         --look pixl:<version> | colorimetric (default): PIXL's look (Pass 70)
                         --master-reach <r> states its gamut reach (the report's, needed by
                         --region)
  --tonemap <op>         bt2390 | hable | reinhard | clip   (HDR source → the --color space)
  --tonemap-mode <m>     per-channel | max-rgb | luminance: what the curve is applied to
                         (per-channel); --sdr-mode the same for --sdr
  --source-peak <n|file> source peak in cd/m², or `file` to read clli/mdcv/intensity_target
  --target-peak <n>      output white in cd/m² (100 reference SDR, 203 BT.2408)
  --gamut <mode>         compress | clip; with --color, compress is the master's (its reach
                         measured, or stated by --master-reach)
  --expand <op>          linear | bt2446a   (SDR source → the --color HDR space, default pq)
  --sdr-white <n>        linear expansion: where SDR white lands, cd/m² (203)
  --peak <n>             HDR output peak, cd/m² (1000): HLG's nominal display, PQ's clip
  --hdr-white <n>        grade or linear-resample a PQ/HLG source as HDR: the working
                         space's white in cd/m²; --hdr-peak <n> its peak (1000)
  --limit <l>            above the HDR peak: clip (default) | rolloff:<knee>:<source max>,
                         both in cd/m² (with --hdr-white or --expand)
  --headroom <stops>     output the HDR headroom plane instead of the picture
  --sdr <space>          render the HDR master (--hdr-white, or --expand) for an SDR
                         display in that space; --sdr-op bt2390|hable|reinhard|clip,
                         --sdr-source-peak <n> (the master's peak), --sdr-target-peak
                         <n> (203), --sdr-gamut compress|clip
  --gain-map <mode>      a gain-map source (required for one): base, or
                         apply:<stops>:<pq|hlg> — the HDR rendition for a display
                         with that headroom, which needs --hdr-white
  --gain-map-out <s>,<c>,<q>,<min>,<max>,<cap min>,<cap max>
                         jpeg/avif with --sdr: write a gain map beside the SDR
                         base — scale 1/2/4/8, 1 or 3 channels, the map's quality,
                         its gain range and display headrooms in stops (gamma 1,
                         offsets 1/64)
  --overlay <png>,<x>,<y>,<width>,<opacity>
                         composite a picture onto the output (fractions of it)
  --sharpen-output <amount>,<radius>,<detail>,<masking>
                         sharpen for the output size, in sRGB, radius in output
                         pixels
  --measure <at>         print the render's own statistics: output (the encoder's
                         buffer, encoded values) or working (the float buffer
                         before the egress, linear light)
  --no-bpc               disable black point compensation
  --raw <mode>           develop | scene | preview   (required for a RAW source)
  --raw-linear           develop without the sRGB transfer curve
  --raw-half             develop or scene at half size: one pixel per cell of
                         the colour filter array, each colour its photosites'
                         mean (no demosaic; 2 × 2 Bayer, 3 × 3 X-Trans)
  --raw-off <steps>      develop without these of its steps, comma-separated:
                         scaling, demosaic, wb, calibrate (without calibrate
                         the frame is camera RGB: name it with --assign)
  --highlights <mode>    scene: clip | unclipped | blend | opposed | diffused (default clip)
  --demosaic <d>         scene: classic (PPG / Markesteijn) | ahd (Bayer only) (default classic)
  --raw-wb <K>,<tint>    scene: balance for this white (as shot otherwise)
  --raw-denoise <l>,<c>[,<reach>]  scene: noise reduction strengths, in linear light, and
                         the reach (a fraction of the shorter side; this CLI's 0.03 if left out)
  --dng-opcodes <l1>,<l2>  develop or scene: apply or skip a DNG's OpcodeList1
                         and OpcodeList2 (apply,apply by default here)
  --raw-colour <profile.json>  develop or scene with this camera profile (a
                         CameraProfile as JSON, e.g. probe --profile-json's)
                         in place of the file's own;
                         or pixl:<version>, PIXL's camera database (probe's
                         `pixl colour` line says which versions hold the camera)
  --strip                write no metadata at all
  --uncompressed         dng, linear-dng: skip compression
  --predictor <1-7>      dng, linear-dng: the lossless JPEG predictor (default 1)
  --embed-original       dng: the camera's own file inside the DNG
  --jxl-tiles            dng: lossless JPEG XL tiles (DNG 1.7), with --effort
                         (as for jxl) and --interleave (1, the mosaic as it is,
                         by default; or the CFA's repeat, a layout not yet
                         checked against an Adobe-written file)
  --deflate              linear-dng: deflate with the floating-point predictor (floats)

  Framing (orientation first, straighten and crop after the grade)
  --orient <1-8>         apply that EXIF orientation (pass what probe reported)
  --rotate <deg>         straighten, -45..45, clockwise
  --crop <x,y,w,h>       keep that rectangle, in fractions of the frame
  --t-vertical <deg>     perspective (Upright): + spreads the top; --t-horizontal <deg>
                         (+ spreads the right), --t-rotate <deg>, --t-aspect <-1..1>,
                         --t-scale <f>, --t-offset <x,y>, --focal <f> (fraction of the
                         diagonal: 35 mm-equivalent / 43.27; 1)
  --outside crop|transparent|refuse   pixels a rotation or transform leaves with no
                         picture behind them (refuse)
  --region <x,y,w,h,m>   output only that rectangle of the frame, in pixels, graded
                         with m pixels of context around it

  Lens corrections (after the orientation, before the grade; the warp samples with
  --resampler, and every model is centred on the frame)
  --lens-poly3 <k1> | --lens-poly5 <k1,k2> | --lens-ptlens <a,b,c>
  --lens-rect <k0,k1,k2,k3,p1,p2>   distortion (Lensfun's models, DNG WarpRectilinear)
  --lens-unit shorter|diagonal|corner|focal:<x>,<y>   what r = 1 is (shorter)
  --lens-amount <0..2>   how much of the distortion to correct (1)
  --lens-ca <red,blue>   lateral CA: red and blue scaled radially about the centre
  --lens-planes frame|camera   whose channels --lens-ca moves and an RGB --flat-field
                         gains: the frame's primaries, or a developed RAW's camera
                         planes (required with either)
  --lens-vignette <k1,…> vignetting, 1 + k1 r² + k2 r⁴ …, divided out;
                         --lens-vignette-multiply to multiply by it instead
  --lens-outside crop|transparent|refuse   pixels with no picture behind them (refuse)
  --lens-fisheye <projection>,<focal>   a fisheye made rectilinear: equidistant,
                         equisolid, orthographic, stereographic or thoby; focal in
                         --lens-unit
  --lens-scale <0.1..10> the corrected frame's magnification (1); below 1 shows more
  --flat-field <png>[,divide|multiply[,<full scale>]]   a gain plane (grey or RGB) at
                         the picture's aspect, on the sensor's light (divide, 1)
  --lens-dng             a DNG's own OpcodeList3 for the --raw develop, in place of
                         the --lens-* models (with --lens-outside and --resampler)

  Retouching (after the lens, before the grade; in the order given; positions are
  fractions of the frame, radii and feathers of its shorter side)
  --clone <cx,cy,r,dx,dy[,feather]>   copy the disc from (dx, dy) away, repeatable
  --heal <cx,cy,r,dx,dy[,feather]>    the same, fitted to its surroundings, repeatable
  --fill <cx,cy,r[,feather]>          rebuild the disc from the rest of the frame, repeatable;
                         --fill-patch <odd px> (7), --fill-iterations <n> (5), --fill-seed <n> (1)
  --remove <cx,cy,r[,feather]>        fill the disc with an inpainting model (--features enhance):
                         --remove-model <migan_512_places2.onnx> --ai-runtime <lib>, MI-GAN's
                         tensors (image and output at mean/std 0.5, mask 0 = fill),
                         --remove-grid <px> (512),
                         --remove-context <x> (1.5), --ai-threads <n> (8)
  --red-eye <cx,cy,r[,desat,darken]>  a round pupil (1, 0.3), repeatable
  --pet-eye <cx,cy,r[,amount,level]>  a round pupil pulled to a dark neutral (1, 0.05)
  --catchlight <cx,cy,r[,level,feather]>  a catchlight on the --pet-eye before it (0.9, 0), repeatable
  --retouch-refine <spec>  snap every step's hole (or pupils) to the picture's edges,
                         in --mask-refine's syntax; the heal-source ring clears it too
  --retouch-space srgb|linear         where edges blend and heals solve (srgb)

  Grading. The flags below build a two-stage grade: physics in linear light,
  then the look in sRGB. Every value is the identity unless given.
  --grade <look.json>    a whole Grade as JSON;
                         replaces the flags below
  --temperature <K>      white balance: the illuminant the neutral was lit by (6504 = none)
  --tint <duv>           white balance tint, CIE Δuv (+ magenta, − green)
  --exposure <stops>     linear-light exposure
  --add-color <r,g,b,a>  add light of an sRGB colour, amount a, in linear light
                         (placed by the mask flags below)
  --highlights <-1..1>   --shadows, --whites, --blacks: tonal bands, in sRGB
  --contrast <f>         about the sRGB mid grey 0.435   --saturation <f>
  --vibrance <-1..1>     with skin protection 0.8
  --defringe <p,g>       purple and green fringe amounts 0..1 (hues 290° and 115°
                         ±30°, edges σ 0.0008, steps 0.03–0.10), in sRGB, first
  --lut <file.cube>      a 3D or 1D LUT, in sRGB; --lut-amount <0..1> (1);
                         --lut-domain clamp (default) | scale | extend: what a
                         value outside the table's domain gets
  --denoise <0..1>       luminance noise reduction, in sRGB, before the look;
                         --denoise-color <0..1> for colour noise; both at detail 0.5;
                         --denoise-reach <fraction> of the shorter side (this CLI's 0.03)
  --dehaze <-1..1>       dark-channel dehaze, patch 0.01 of the shorter side
  --smooth <r>,<s>       adjustment smoothing on --dehaze, the tone bands and --vibrance:
                         radius r (0.001..0.1 of the shorter side), strength s (0..1)
  --tone-base <r>,<e>    the tone bands' weights read a guided base of the luma:
                         radius r (0.001..0.1 of the shorter side), epsilon e (1e-4..1)
  --tone-laplacian <r>,<s>,<d>  ... or a local Laplacian base: radius r (0.001..0.1),
                         sigma s (0.01..1 in luma), level spacing d (s/8..s)
  --sharpen <0..3>       radius 1 px, detail 0.25, masking 0
  --clarity <-1..1>      local contrast at 0.02 of the shorter side, midtones 0.5;
                         --texture <-1..1> the same at 0.002, every tone
  --vignette <-1..1>     centred on the frame, midpoint 0.5, feather 0.5, highlights 0.3
  --grain <0..1>         size 0.001 of the shorter side, roughness 0.5; --grain-seed <n> (1)
  --dither <seed>        triangular-PDF dither on the one float→integer rounding

  Masking (the flags build one layer; a mask is always in fractions of the frame)
  --mask-polygon <points>  one contour as `x,y x,y x,y`, repeatable; normalised 0..1
  --mask-subtract        the next mask component takes away
  --mask-edges <σ,lo,hi> an edge component: σ a fraction of the shorter side,
                         lo/hi luminance steps (keyed in sRGB)
  --mask-raster <p.png>  an 8/16-bit greyscale plane at the frame's aspect
  --mask-fill <rule>     nonzero (default) | evenodd
  --mask-feather <0...5> a fraction of the frame's shorter side
  --mask-feather-edge <e>  zero (default: a shape fades out at the frame's edge)
                         | extend (a plane that runs off the frame stays solid)
  --layer-opacity <0..1> the layer's weight (1)
  --blend <mode>         normal (default) | multiply | screen | overlay | softlight
                         | hardlight | darken | lighten | difference | add, in sRGB
  --mask-linear <x0,y0,x1,y1>  a linear gradient: full at (x0,y0), none from (x1,y1)
  --mask-radial <cx,cy,rx,ry,deg,feather>  an ellipse, radii fractions of the
                         shorter side, turned clockwise, feathered inward (0..1)
  --mask-bidirectional <x0,y0,cx,cy,x1,y1>  none at (x0,y0), full at (cx,cy),
                         none at (x1,y1); points may lie up to a frame outside
  --mask-ramp <ramp>     the gradients' ramp: smoothstep (default) | linear
  --mask-depth <map.png> <near,far,soft>  a band of a depth map (larger farther),
                         in its own 0..1 units, resampled bilinearly
  --mask-disparity <map.png> <near,far,soft>  the same on a disparity map
                         (larger nearer, so near ≥ far)
  --mask-refine <spec>   snap every component's edge to the picture's (keyed
                         in sRGB): guided,radius,epsilon[,colour] |
                         snap,distance | solver,sigma_spatial,sigma_luma,
                         sigma_chroma,lambda,iterations |
                         matting,band,epsilon,iterations
  --mask-smooth <0..0.05>   smooth every component's contour (of the shorter side)
  --mask-contrast <0..1>    harden every component's edge about its middle
  --mask-shift <-0.05..0.05>  move every component's edge out (> 0) or in
  --mask-edge <smooth,feather,contrast,shift>  the same once on the whole mask
  --inspect-mask         write the mask's coverage instead of the picture (one
                         channel; with --channels 1)"
    );
}

/// Every model named before the first flag × every `--ai-provider` given
/// (the CPU when none is), fed a synthetic `--size`² image through the
/// Real-ESRGAN tensor convention, or every declared input with
/// `--declared`. The budgets are this CLI's generous ones; the report says
/// what was measured.
fn run_benchmark(args: &[String]) -> Result<(), PixlError> {
    let models: Vec<&String> = args.iter().take_while(|a| !a.starts_with("--")).collect();
    if models.is_empty() {
        return Err(PixlError::invalid_public(
            "model",
            "benchmark needs at least one model",
        ));
    }
    let mut providers = Vec::new();
    for (i, a) in args.iter().enumerate() {
        if a == "--ai-provider" {
            providers.push(match args.get(i + 1).map(String::as_str) {
                Some("coreml") => ExecutionProvider::CoreMl {
                    units: CoreMlUnits::All,
                    format: CoreMlFormat::MlProgram,
                    static_shapes: false,
                    low_precision_gpu: false,
                    cache: None,
                },
                Some(p) if p.starts_with("cuda") => ExecutionProvider::Cuda {
                    device: p.trim_start_matches("cuda:").parse().unwrap_or(0),
                },
                Some(p) if p.starts_with("directml") => ExecutionProvider::DirectMl {
                    device: p.trim_start_matches("directml:").parse().unwrap_or(0),
                },
                _ => ExecutionProvider::Cpu,
            });
        }
    }
    if providers.is_empty() {
        providers.push(ExecutionProvider::Cpu);
    }
    let size = num(args, "--size", 256u32);
    // `--condition 0.03` is a constant plane after the colour channels;
    // `--condition name=0.03` a named tensor. Repeatable, in model order.
    let mut conditioning = Vec::new();
    for (i, a) in args.iter().enumerate() {
        if a == "--condition" {
            let spec = args.get(i + 1).map(String::as_str).unwrap_or("");
            let (name, value) = match spec.split_once('=') {
                Some((n, v)) => (Some(n), v),
                None => (None, spec),
            };
            let value = ConditionValue::Stated {
                value: value.parse().map_err(|_| {
                    PixlError::invalid_public("--condition", format!("not a number: {spec}"))
                })?,
            };
            conditioning.push(match name {
                Some(n) => Conditioning::Tensor {
                    name: n.to_string(),
                    value,
                },
                None => Conditioning::Channel { value },
            });
        }
    }
    // `--shape name=1x2x2`, repeatable: every input at a stated shape.
    let mut shapes = Vec::new();
    for (i, a) in args.iter().enumerate() {
        if a == "--shape" {
            let spec = args.get(i + 1).map(String::as_str).unwrap_or("");
            let (name, dims) = spec.split_once('=').unwrap_or((spec, ""));
            shapes.push(FeedInput {
                name: name.to_string(),
                shape: dims.split('x').map(|d| d.parse().unwrap_or(0)).collect(),
            });
        }
    }
    let feed = if !shapes.is_empty() {
        BenchmarkFeed::Shapes { inputs: shapes }
    } else if args.iter().any(|a| a == "--declared") {
        BenchmarkFeed::Declared
    } else {
        BenchmarkFeed::Image {
            input: TensorSpec::nchw_rgb_unit(flag(args, "--ai-in").unwrap_or("input")),
            width: size,
            height: size,
            conditioning,
        }
    };
    let mut cases = Vec::new();
    for m in &models {
        for p in &providers {
            cases.push(BenchmarkCase {
                name: format!(
                    "{} on {p:?}",
                    std::path::Path::new(m.as_str())
                        .file_name()
                        .map(|n| n.to_string_lossy().into_owned())
                        .unwrap_or_else(|| m.to_string())
                ),
                model: ModelRef::Onnx(OnnxModel {
                    model_path: m.to_string(),
                    runtime_library: flag(args, "--ai-runtime").unwrap_or("").to_string(),
                    provider: p.clone(),
                    session: SessionSpec {
                        threads: num(args, "--ai-threads", 4),
                        optimisation: GraphOptimisation::All,
                        deterministic: true,
                        intra_op_spinning: flag(args, "--ai-spin") == Some("on"),
                        cpu_arena: flag(args, "--ai-arena") != Some("off"),
                        dimensions: Vec::new(),
                    },
                }),
                feed: feed.clone(),
            });
        }
    }
    let report = benchmark(BenchmarkRequest {
        cases,
        repeats: num(args, "--repeats", 5),
        budgets: Budgets {
            max_load_ms: 60_000,
            max_run_ms: 60_000,
            max_memory_mb: 65_536,
        },
        cancel: None,
        sessions: Vec::new(),
    })?;
    if let Some(v) = &report.runtime_version {
        println!("ONNX Runtime {v}");
    }
    for c in &report.cases {
        match &c.error {
            Some(e) => println!(
                "{}: {} — {e}",
                c.name,
                if c.registered {
                    "did not run"
                } else {
                    "provider not registered"
                }
            ),
            None => println!(
                "{}: load {} ms, first run {} ms, median {} ms over {} runs, peak +{:.0} MB, outputs {:?}, repeatable {:?}",
                c.name,
                c.load_ms.unwrap_or(0),
                c.first_run_ms.unwrap_or(0),
                c.median_run_ms.map_or("—".into(), |m| m.to_string()),
                c.runs,
                c.peak_memory_delta_mb.unwrap_or(0.0),
                c.output_shapes,
                c.repeatable
            ),
        }
    }
    Ok(())
}

fn run_suggest(args: &[String]) -> Result<(), PixlError> {
    let path = args
        .first()
        .ok_or_else(|| PixlError::invalid_public("path", "suggest needs a file"))?;
    let threads: u32 = num(args, "--threads", 4);
    let info = probe(Source::Path(path.clone()))?;
    if let Some(j) = &info.jpeg {
        println!(
            "jpeg        quality={:?} subsampling={:?} progressive={} optimized_huffman={} dri={} components={}",
            j.quality,
            j.subsampling,
            j.progressive,
            j.optimized_huffman,
            j.restart_interval,
            j.components
        );
    }
    if let Some(h) = &info.heif {
        println!(
            "heif        codec={:?} chroma={:?} bit_depth={}",
            h.codec, h.chroma, h.bit_depth
        );
        if let Some(g) = &h.grid {
            println!(
                "            grid of {} x {} tiles, each {}x{}",
                g.columns, g.rows, g.tile_width, g.tile_height
            );
        }
    }
    if let Some(p) = &info.png {
        println!(
            "png         bit_depth={} color_type={} interlaced={} palette={}",
            p.bit_depth, p.color_type, p.interlaced, p.has_palette
        );
    }
    if let Some(w) = &info.webp {
        println!(
            "webp        lossless={} alpha={} animated={}",
            w.lossless, w.has_alpha, w.animated
        );
    }
    if let Some(x) = &info.jxl {
        println!(
            "jxl         lossless={:?} uses_original_profile={} jpeg_reconstruction={}",
            x.lossless, x.uses_original_profile, x.has_jpeg_reconstruction
        );
    }
    if let Some(t) = &info.tiff {
        println!(
            "tiff        compression={:?} (tag {}) predictor={} planar={}",
            t.compression, t.compression_tag, t.predictor, t.planar
        );
    }
    if let Some(c) = &info.master_cache {
        print_master_cache("master cache", c);
    }
    if let Some(d) = &info.dng {
        println!(
            "dng         {} {}{}{}, baseline exposure {:+.3}, forward matrix {}, opcodes {:?} {:?} {:?}",
            d.version,
            d.compression,
            if d.linear { ", linear" } else { "" },
            if d.floating_point {
                ", floating point"
            } else {
                ""
            },
            d.baseline_exposure,
            d.has_forward_matrix,
            d.opcodes1,
            d.opcodes2,
            d.opcodes3
        );
        for o in &d.opcode_list3 {
            println!(
                "dng list 3  {} (opcode {}, DNG {}{}{}): {}",
                o.name,
                o.id,
                o.version,
                if o.optional { ", optional" } else { "" },
                if o.preview_may_skip {
                    ", preview may skip"
                } else {
                    ""
                },
                match (&o.params, &o.problem) {
                    (Some(p), _) => format!("{p:?}").chars().take(240).collect::<String>(),
                    (None, Some(e)) => e.clone(),
                    (None, None) => String::new(),
                }
            );
        }
    }
    match suggest_encode(info, threads) {
        Ok(encode) => println!("suggest     {encode:?}"),
        Err(e) => println!("suggest     {e}"),
    }
    Ok(())
}

fn run_analyze(args: &[String]) -> Result<(), PixlError> {
    for name in ["--focus", "--focus-mask", "--orientation-bins", "--phash"] {
        if present(args, name) || flag(args, name).is_some() {
            return Err(PixlError::invalid_public(
                name,
                "focus, perceptual hash and weights were deleted with analyze; the graph's Measure has no such node",
            ));
        }
    }
    let path = args
        .first()
        .ok_or_else(|| PixlError::invalid_public("path", "analyze needs a file"))?;
    // The CLI is the caller, so it may sniff; the engine still gets an explicit format.
    let info = probe(Source::Path(path.clone()))?;
    let raw = match (info.input, flag(args, "--raw")) {
        (InputFormat::Raw, Some(_)) => raw_mode(args)?,
        (InputFormat::Raw, None) => Some(RawMode::EmbeddedPreview),
        _ => None,
    };
    let hdr = hdr_from_flags(args);
    if let Some(h) = &hdr
        && h.reference_white_nits != 203.0
    {
        return Err(PixlError::invalid_public(
            "--hdr-white",
            "the graph's 1.0 is 203 cd/m² — state 203",
        ));
    }
    let orientation = Orientation::from_exif(num(args, "--orientation", 1))
        .ok_or_else(|| bad_flag("--orientation: an EXIF orientation, 1-8"))?;
    let lens = lens_from_flags(args)?;
    let gain_map = gain_map_from_flags(args)?;
    let mut b = GraphBuilder::new();
    let (mut cur, source_info) = b.source(
        &Source::Path(path.clone()),
        info.input,
        raw.as_ref(),
        gain_map.as_ref(),
        orientation,
        lens.as_ref(),
        hdr.as_ref(),
    )?;
    // `--hdr-white N [--hdr-peak M]`: measure a PQ/HLG source in linear
    // light with M cd/m² as its peak.
    if let (Some(h), Some(i)) = (&hdr, &source_info)
        && i.transfer != SignalTransfer::Sdr
    {
        cur = b.add(
            "headroom",
            NodeKind::HeadroomCeiling(HeadroomCeiling {
                peak: MasterPeak::Nits(h.peak_nits),
                ceiling: Ceiling::Nits(h.peak_nits),
            }),
            &[("image", cur)],
        );
    }
    // The graph's Measure is always the linear working image; `--linear` is
    // accepted as the same choice.
    let measure = b.add(
        "measure",
        NodeKind::Measure(MeasureNode {
            measure: Measure {
                at: MeasureAt::Working,
                domain: AnalysisDomain::Linear,
                bins: num(args, "--bins", 256),
                percentiles: vec![0.1, 1.0, 5.0, 50.0, 95.0, 99.0, 99.9],
                clip_low: 0.0,
                clip_high: 1.0,
                hue_bins: 12,
                stride: num(args, "--stride", 1),
                transparent: TransparentPixels::Exclude,
                noise: false,
                scopes: None,
            },
            signal: None,
        }),
        &[("image", cur)],
    );
    let report = b.render(
        "measure",
        measure,
        threads(args),
        limits_from_flags(args)?,
        Vec::new(),
        HashMap::new(),
    )?;
    let stats: ImageStats = measurement_from(&report, "measure")?;
    print_stats(&stats, "");
    if let Some(noise) = &stats.noise {
        println!(
            "noise       luma {:.5}, chroma {:?}",
            noise.luminance, noise.color
        );
    }
    println!("time        analyze {} ms", stats.analyze_ms);
    Ok(())
}

/// Every value of a repeatable flag, in order.
fn flags<'a>(args: &'a [String], name: &str) -> Vec<&'a str> {
    args.array_windows()
        .filter(|[flag, _]| flag == name)
        .map(|[_, value]| value.as_str())
        .collect()
}

fn run_measure_mask(args: &[String]) -> Result<(), PixlError> {
    let path = args
        .first()
        .ok_or_else(|| PixlError::invalid_public("mask", "measure-mask needs a 16-bit PNG"))?;
    let mask_info = probe(Source::Path(path.clone()))?;
    let (mw, mh) = (mask_info.width, mask_info.height);
    let threshold = num(args, "--threshold", 0.5f32);
    let mut compare = Vec::new();
    for (i, v) in flags(args, "--compare").into_iter().enumerate() {
        let (p, t) = match v.rsplit_once('@') {
            Some((p, t)) => (
                p,
                t.parse()
                    .map_err(|_| bad_flag(&format!("--compare: <png>[@threshold], got `{v}`")))?,
            ),
            None => (v, threshold),
        };
        let info = probe(Source::Path(p.to_string()))?;
        if (info.width, info.height) != (mw, mh) {
            return Err(PixlError::invalid_public(
                &format!("compare[{i}]"),
                format!(
                    "{}x{} does not match the mask's {}x{}",
                    info.width, info.height, mw, mh
                ),
            ));
        }
        compare.push((p.to_string(), t));
    }
    let depth = match flag(args, "--depth") {
        Some(p) => {
            let info = probe(Source::Path(p.to_string()))?;
            if (info.width, info.height) != (mw, mh) {
                return Err(PixlError::invalid_public(
                    "depth",
                    format!(
                        "{}x{} does not match the mask's {}x{}",
                        info.width, info.height, mw, mh
                    ),
                ));
            }
            Some((
                p.to_string(),
                num(args, "--edge-percentile", 90.0f32),
                num(args, "--edge-tolerance", 2u32),
            ))
        }
        None => None,
    };
    let mut b = GraphBuilder::new();
    let frame = b.add(
        "frame",
        NodeKind::Solid(Solid {
            rect: Rect::new(0, 0, mw, mh),
            rgb: [0.0; 3],
            alpha: 1.0,
            colour: ColourState {
                headroom_nits: None,
                referred: Referred::Display,
                unbounded: false,
            },
        }),
        &[],
    );
    let add_plane = |b: &mut GraphBuilder, file: &str, name: &str| -> Uid {
        b.add(
            name,
            NodeKind::MaskRaster(MaskRaster {
                raster: RasterMask {
                    source: RasterRef::Png(file.to_string()),
                    resampler: Resampler::Nearest,
                },
            }),
            &[("frame", frame)],
        )
    };
    let mask = add_plane(&mut b, path, "mask");
    let mut inputs: Vec<(&str, Uid)> = vec![("mask", mask)];
    for (i, (p, _)) in compare.iter().enumerate() {
        let u = add_plane(&mut b, p, &format!("compare{i}"));
        inputs.push(("compare", u));
    }
    if let Some((p, _, _)) = &depth {
        let u = add_plane(&mut b, p, "depth");
        inputs.push(("depth", u));
    }
    let measure = b.add(
        "measure",
        NodeKind::MaskMeasure(MaskMeasureNode {
            threshold,
            compare: compare.iter().map(|(_, t)| *t).collect(),
            boundary_tolerance: num(args, "--tolerance", 2u32),
            depth: depth.as_ref().map(|(_, percentile, tolerance)| DepthEdges {
                edge_percentile: *percentile,
                edge_tolerance: *tolerance,
            }),
        }),
        &inputs,
    );
    let report = b.render(
        "measure",
        measure,
        threads(args),
        limits_from_flags(args)?,
        Vec::new(),
        HashMap::new(),
    )?;
    let r: MaskMeasureReport = measurement_from(&report, "measure")?;
    let s = &r.shape;
    let opt = |v: Option<f64>| v.map_or("-".into(), |v| format!("{v:.4}"));
    println!("size        {}x{}", r.width, r.height);
    println!(
        "shape       {} px ({:.2}%), {} component(s), largest {}, {} hole(s) of {} px",
        s.pixels,
        s.area_fraction * 100.0,
        s.components,
        opt(s.largest_share),
        s.holes,
        s.hole_pixels
    );
    println!(
        "outline     perimeter {}, fragmentation {}, bounds {}",
        s.perimeter,
        opt(s.fragmentation),
        s.bounds.map_or("-".into(), |b| format!(
            "{}x{} at {},{}",
            b.width, b.height, b.x, b.y
        ))
    );
    for (i, c) in r.compare.iter().enumerate() {
        println!(
            "compare[{i}]  IoU {}, boundary precision {}, recall {}, F {}",
            opt(c.iou),
            opt(c.boundary_precision),
            opt(c.boundary_recall),
            opt(c.boundary_f)
        );
    }
    if let Some(d) = &r.depth {
        let spread = |s: Option<DepthSpread>| {
            s.map_or("-".into(), |s| {
                format!("median {:.4}, IQR {:.4}", s.median, s.iqr)
            })
        };
        println!("depth in    {}", spread(d.inside));
        println!("depth out   {}", spread(d.outside));
        println!(
            "depth       median ratio {}, IQR ratio {}, {} edge px (≥ {:.4e}), boundary alignment {}",
            opt(d.median_ratio),
            opt(d.iqr_ratio),
            d.depth_edges,
            d.edge_threshold,
            opt(d.boundary_alignment)
        );
    }
    Ok(())
}

/// Every statistic, one per line, each line started with `indent`.
fn print_stats(stats: &ImageStats, indent: &str) {
    println!(
        "{indent}size        {}x{}, {} channels, {:?}",
        stats.width, stats.height, stats.channels, stats.depth
    );
    println!(
        "{indent}measured    {} pixels in {} ({:?})",
        stats.pixels_measured, stats.space, stats.domain
    );
    println!(
        "{indent}luma        mean {:.4}  stddev {:.4}",
        stats.luma_mean, stats.luma_stddev
    );
    let pct: Vec<String> = stats
        .luma_percentiles
        .iter()
        .map(|p| format!("p{}={:.4}", p.percentile, p.value))
        .collect();
    println!("{indent}percentiles {}", pct.join("  "));
    let names: &[&str] = if stats.channels <= 2 {
        &["grey"]
    } else {
        &["red", "green", "blue"]
    };
    for (c, name) in names.iter().enumerate() {
        let gain = match stats.grey_world_gain.get(c) {
            Some(Some(g)) => format!("  grey-world gain {g:.4}"),
            Some(None) => "  grey-world gain: mean is zero".to_string(),
            None => String::new(),
        };
        println!(
            "{indent}{name:<6}      mean {:.4}  clipped low {:.2}%  high {:.2}%{gain}",
            stats.channel_mean[c],
            stats.clipped_low[c] * 100.0,
            stats.clipped_high[c] * 100.0
        );
    }
    if !stats.hue_histogram.is_empty() {
        println!(
            "{indent}saturation  mean {:.4}, {} neutral pixels",
            stats.mean_saturation, stats.neutral_pixels
        );
        for b in &stats.hue_histogram {
            let share = b.count as f64 / stats.pixels_measured as f64 * 100.0;
            println!(
                "{indent}  {:>3}°-{:<3}° {:>6.2}%  sat {:.3}",
                b.hue_start as u32, b.hue_end as u32, share, b.mean_saturation
            );
        }
    }
    let bar = |h: &Histogram| -> String {
        let peak = h.counts.iter().copied().max().unwrap_or(1).max(1);
        let cols = 64usize;
        (0..cols)
            .map(|i| {
                let lo = i * h.counts.len() / cols;
                let hi = ((i + 1) * h.counts.len() / cols).max(lo + 1);
                let v = h.counts[lo..hi].iter().copied().max().unwrap_or(0);
                [' ', '.', ':', '-', '=', '+', '*', '#'][(v * 7 / peak) as usize]
            })
            .collect()
    };
    println!("{indent}luma hist   |{}|", bar(&stats.luma_histogram));
    for (c, name) in names.iter().enumerate() {
        println!("{indent}{name:<6} hist |{}|", bar(&stats.histograms[c]));
    }
}

/// The grade the flags describe, or none. Two stages: the physics (white
/// balance, exposure) in linear light, then the look (tone, contrast,
/// saturation, vibrance, LUT) in sRGB — a decision this CLI makes as the caller.
fn grade_from_flags(args: &[String]) -> Result<Option<Grade>, PixlError> {
    if let Some(path) = flag(args, "--grade") {
        return grade_preset(path).map(Some);
    }
    let f = |name: &str| -> Option<f32> { flag(args, name).and_then(|v| v.parse().ok()) };
    // Pass 94a: one smoothing for every op below that takes one.
    let smooth = numbers::<f32>(args, "--smooth", 2)?.map(|v| AdjustmentSmoothing {
        radius: v[0],
        strength: v[1],
    });
    // Pass 106b's guided base, or Pass 118a's local Laplacian.
    let tone_base = match (
        numbers::<f32>(args, "--tone-base", 2)?,
        numbers::<f32>(args, "--tone-laplacian", 3)?,
    ) {
        (Some(_), Some(_)) => {
            return Err(bad_flag(
                "--tone-base and --tone-laplacian: one base, not both",
            ));
        }
        (Some(v), None) => Some(ToneBase::Guided(GuidedBase {
            radius: v[0],
            epsilon: v[1],
        })),
        (None, Some(v)) => Some(ToneBase::LocalLaplacian(LocalLaplacianBase {
            radius: v[0],
            sigma: v[1],
            spacing: v[2],
        })),
        (None, None) => None,
    };

    let mut linear = Vec::new();
    if f("--temperature").is_some() || f("--tint").is_some() {
        linear.push(GradeOp::WhiteBalance(WhiteBalance {
            temperature_kelvin: f("--temperature").unwrap_or(6504.0),
            tint: f("--tint").unwrap_or(0.0),
        }));
    }
    if let Some(exposure) = f("--exposure") {
        linear.push(GradeOp::Primary(Primary {
            exposure,
            ..Primary::IDENTITY
        }));
    }
    if let Some(v) = numbers::<f32>(args, "--add-color", 4)? {
        // Light of an sRGB colour, added in linear light.
        linear.push(GradeOp::AddColor(AddColor {
            color: Rgb {
                r: v[0],
                g: v[1],
                b: v[2],
            },
            space: ColorSpaceRef::Srgb,
            amount: v[3],
        }));
    }

    let mut srgb = Vec::new();
    if f("--denoise").is_some() || f("--denoise-color").is_some() {
        srgb.push(GradeOp::Denoise(Denoise {
            luminance: f("--denoise").unwrap_or(0.0),
            luminance_detail: 0.5,
            color: f("--denoise-color").unwrap_or(0.0),
            color_detail: 0.5,
            reach: f("--denoise-reach").unwrap_or(DENOISE_REACH),
        }));
    }
    if let Some(amount) = f("--dehaze") {
        srgb.push(GradeOp::Dehaze(Dehaze {
            amount,
            radius: 0.01,
            smoothing: smooth,
        }));
    }
    if let Some(amount) = f("--sharpen") {
        srgb.push(GradeOp::Sharpen(Sharpen {
            amount,
            radius: 1.0,
            detail: 0.25,
            masking: 0.0,
        }));
    }
    for (name, radius, midtones) in [("--clarity", 0.02, 0.5), ("--texture", 0.002, 0.0)] {
        if let Some(amount) = f(name) {
            srgb.push(GradeOp::LocalContrast(LocalContrast {
                amount,
                radius,
                midtones,
            }));
        }
    }
    let tone = Tone {
        highlights: f("--highlights").unwrap_or(0.0),
        shadows: f("--shadows").unwrap_or(0.0),
        whites: f("--whites").unwrap_or(0.0),
        blacks: f("--blacks").unwrap_or(0.0),
        smoothing: smooth,
        base: tone_base,
    };
    if [tone.highlights, tone.shadows, tone.whites, tone.blacks]
        .iter()
        .any(|v| *v != 0.0)
    {
        srgb.push(GradeOp::Tone(tone));
    }
    if f("--contrast").is_some() || f("--saturation").is_some() {
        srgb.push(GradeOp::Primary(Primary {
            contrast: f("--contrast").unwrap_or(1.0),
            contrast_pivot: 0.435,
            saturation: f("--saturation").unwrap_or(1.0),
            ..Primary::IDENTITY
        }));
    }
    if let Some(v) = numbers::<f32>(args, "--defringe", 2)? {
        // Lightroom's purple and green hue ranges, in HSV degrees.
        let band = |centre: f32, amount: f32| FringeBand {
            hue: KeyBand {
                centre,
                width: 60.0,
                softness: 20.0,
            },
            amount,
        };
        srgb.insert(
            0,
            GradeOp::Defringe(Defringe {
                purple: band(290.0, v[0]),
                green: band(115.0, v[1]),
                edges: EdgeKey {
                    sigma: 0.0008,
                    low: 0.03,
                    high: 0.10,
                },
            }),
        );
    }
    if let Some(amount) = f("--vibrance") {
        srgb.push(GradeOp::Vibrance(Vibrance {
            amount,
            skin_protection: 0.8,
            smoothing: smooth,
        }));
    }
    if let Some(path) = flag(args, "--lut") {
        srgb.push(GradeOp::Lut {
            lut: LutRef::Path(path.to_string()),
            amount: f("--lut-amount").unwrap_or(1.0),
            out_of_domain: match flag(args, "--lut-domain") {
                Some("scale") => OutOfDomain::ScaleHeadroom,
                Some("extend") => OutOfDomain::ExtendSlope,
                _ => OutOfDomain::Clamp,
            },
        });
    }
    if let Some(amount) = f("--vignette") {
        srgb.push(GradeOp::Vignette(Vignette {
            amount,
            midpoint: 0.5,
            roundness: 0.0,
            feather: 0.5,
            style: VignetteStyle::Exposure { highlights: 0.3 },
            centre: Point { x: 0.5, y: 0.5 },
            half_size: Point { x: 0.5, y: 0.5 },
            rotation_degrees: 0.0,
        }));
    }
    if let Some(amount) = f("--grain") {
        srgb.push(GradeOp::Grain(Grain {
            amount,
            size: 0.001,
            roughness: 0.5,
            seed: flag(args, "--grain-seed")
                .and_then(|v| v.parse().ok())
                .unwrap_or(1),
            response: GrainResponse::Midtones,
            chroma: ChromaGrain::NONE,
        }));
    }

    let mut stages = Vec::new();
    if !linear.is_empty() {
        stages.push(GradeStage {
            space: GradeSpace::LinearWorking,
            ops: linear,
        });
    }
    if !srgb.is_empty() {
        stages.push(GradeStage {
            space: GradeSpace::Encoded {
                space: ColorSpaceRef::Srgb,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            },
            ops: srgb,
        });
    }
    Ok(if stages.is_empty() {
        None
    } else {
        Some(Grade {
            layers: vec![GradeLayer {
                name: "flags".into(),
                enabled: true,
                opacity: f("--layer-opacity").unwrap_or(1.0),
                mask: mask_from_flags(args)?,
                blend: Blend {
                    mode: blend_mode(flag(args, "--blend").unwrap_or("normal")),
                    // Where the flags put a look: the modes that need a
                    // display-referred range are refused in linear light, and
                    // sRGB is what a user comparing against an editor means.
                    space: GradeSpace::Encoded {
                        space: ColorSpaceRef::Srgb,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                    },
                },
                stages,
            }],
        })
    })
}

fn blend_mode(name: &str) -> BlendMode {
    // One row per variant of the CLI's mode table, keyed by the name with
    // spaces and capitals dropped ("colorburn", "lineardodge" too).
    for mode in BLEND_MODES {
        let key: String = mode.name().chars().filter(|c| *c != ' ').collect();
        if name.eq_ignore_ascii_case(&key) {
            return mode;
        }
    }
    match name.to_ascii_lowercase().as_str() {
        "lineardodge" | "add" => BlendMode::Add,
        _ => BlendMode::Normal,
    }
}

/// A mask from the flags: every `--mask-polygon` is one contour, every
/// `--mask-raster` one painted plane, and `--mask-subtract` makes the next one
/// take away rather than add. Enough to look at real output by hand, which is
/// what this example is for.
/// `--mask-refine`'s method and numbers (Pass 127); a bare `radius,epsilon`
/// is the guided filter by the luminance, as before.
fn refine_from_flag(spec: &str) -> Result<Refine, PixlError> {
    let mut parts: Vec<&str> = spec.split(',').map(str::trim).collect();
    let method = match parts.first() {
        Some(m) if m.parse::<f32>().is_err() => parts.remove(0),
        _ => "guided",
    };
    let colour = method == "guided" && parts.last() == Some(&"colour");
    if colour {
        parts.pop();
    }
    let v: Option<Vec<f32>> = parts.iter().map(|v| v.parse().ok()).collect();
    let refine = match (method, v.as_deref()) {
        ("guided", Some(&[radius, epsilon])) => Refine::Guided(GuidedRefine {
            radius,
            epsilon,
            guide: if colour {
                RefineGuide::Colour
            } else {
                RefineGuide::Luma
            },
        }),
        ("snap", Some(&[distance])) => Refine::EdgeSnap(EdgeSnap { distance }),
        ("solver", Some(&[sigma_spatial, sigma_luma, sigma_chroma, lambda, iterations])) => {
            Refine::BilateralSolver(BilateralSolver {
                sigma_spatial,
                sigma_luma,
                sigma_chroma,
                lambda,
                iterations: iterations as u32,
            })
        }
        ("matting", Some(&[band, epsilon, iterations])) => Refine::Matting(Matting {
            band,
            epsilon,
            iterations: iterations as u32,
        }),
        _ => {
            return Err(bad_flag(&format!(
                "--mask-refine: expected guided,radius,epsilon[,colour] | snap,distance | \
                 solver,sigma_spatial,sigma_luma,sigma_chroma,lambda,iterations | \
                 matting,band,epsilon,iterations, got `{spec}`"
            )));
        }
    };
    Ok(refine)
}

fn mask_from_flags(args: &[String]) -> Result<Option<Mask>, PixlError> {
    let feather_edge = match flag(args, "--mask-feather-edge") {
        Some("extend") => FeatherEdge::Extend,
        _ => FeatherEdge::Zero,
    };
    let feather = Feather {
        radius: flag(args, "--mask-feather")
            .and_then(|v| v.parse().ok())
            .unwrap_or(0.0),
        edge: feather_edge,
    };
    let fill_rule = match flag(args, "--mask-fill") {
        Some("evenodd") => FillRule::EvenOdd,
        _ => FillRule::NonZero,
    };
    let refine = match flag(args, "--mask-refine") {
        None => None,
        Some(spec) => Some(refine_from_flag(spec)?),
    };
    let number = |name: &str| -> Result<f32, PixlError> {
        match flag(args, name) {
            None => Ok(0.0),
            Some(v) => v
                .trim()
                .parse()
                .map_err(|_| bad_flag(&format!("{name}: expected a number, got `{v}`"))),
        }
    };
    let (smooth, contrast, shift) = (
        number("--mask-smooth")?,
        number("--mask-contrast")?,
        number("--mask-shift")?,
    );
    let edge = match flag(args, "--mask-edge") {
        None => None,
        Some(spec) => {
            let v: Option<Vec<f32>> = spec.split(',').map(|v| v.trim().parse().ok()).collect();
            match v.as_deref() {
                Some([smooth, feather, contrast, shift]) => Some(MaskEdge {
                    grow: 0.0,
                    smooth: *smooth,
                    feather: Feather {
                        radius: *feather,
                        edge: feather_edge,
                    },
                    refine: None,
                    contrast: *contrast,
                    shift: *shift,
                }),
                _ => {
                    return Err(bad_flag(&format!(
                        "--mask-edge: expected smooth,feather,contrast,shift, got `{spec}`"
                    )));
                }
            }
        }
    };
    let ramp = match flag(args, "--mask-ramp") {
        Some("linear") => Ramp::Linear,
        _ => Ramp::Smoothstep,
    };

    let mut components = Vec::new();
    let mut subtract_next = false;
    for (i, arg) in args.iter().enumerate() {
        let mode = if subtract_next {
            MaskMode::Subtract
        } else {
            MaskMode::Add
        };
        let shape = match arg.as_str() {
            "--mask-subtract" => {
                subtract_next = true;
                continue;
            }
            "--mask-polygon" => {
                let spec = args.get(i + 1).map(String::as_str).unwrap_or("");
                MaskShape::Polygon(Polygon {
                    contours: vec![Contour {
                        points: parse_points(spec)?,
                    }],
                    fill_rule,
                })
            }
            "--mask-raster" => MaskShape::Raster(RasterMask {
                source: RasterRef::Png(args.get(i + 1).cloned().unwrap_or_default()),
                resampler: Resampler::CatmullRom,
            }),
            "--mask-edges" => {
                let spec = args.get(i + 1).map(String::as_str).unwrap_or("");
                let v: Option<Vec<f32>> = spec.split(',').map(|v| v.trim().parse().ok()).collect();
                match v.as_deref() {
                    Some([sigma, low, high]) => MaskShape::Edges(EdgeKey {
                        sigma: *sigma,
                        low: *low,
                        high: *high,
                    }),
                    _ => {
                        return Err(bad_flag(&format!(
                            "--mask-edges: expected sigma,low,high, got `{spec}`"
                        )));
                    }
                }
            }
            "--mask-linear" => {
                let [x0, y0, x1, y1] = numbers_after(args, i, "--mask-linear", "x0,y0,x1,y1")?;
                MaskShape::LinearGradient(LinearGradient {
                    from: Point { x: x0, y: y0 },
                    to: Point { x: x1, y: y1 },
                    ramp,
                })
            }
            "--mask-radial" => {
                let [cx, cy, rx, ry, rotation, feather] =
                    numbers_after(args, i, "--mask-radial", "cx,cy,rx,ry,deg,feather")?;
                MaskShape::RadialGradient(RadialGradient {
                    centre: Point { x: cx, y: cy },
                    radii: Radii { x: rx, y: ry },
                    rotation,
                    feather,
                    ramp,
                })
            }
            "--mask-bidirectional" => {
                let [x0, y0, cx, cy, x1, y1] =
                    numbers_after(args, i, "--mask-bidirectional", "x0,y0,cx,cy,x1,y1")?;
                MaskShape::BidirectionalGradient(BidirectionalGradient {
                    from: Point { x: x0, y: y0 },
                    centre: Point { x: cx, y: cy },
                    to: Point { x: x1, y: y1 },
                    ramp,
                })
            }
            "--mask-depth" | "--mask-disparity" => {
                let [near, far, softness] = numbers_after(args, i + 1, arg, "near,far,soft")?;
                MaskShape::DepthRange(DepthRange {
                    depth: DepthSource::Raster(RasterRef::Png(
                        args.get(i + 1).cloned().unwrap_or_default(),
                    )),
                    quantity: if arg == "--mask-depth" {
                        DepthQuantity::Depth
                    } else {
                        DepthQuantity::Disparity
                    },
                    near,
                    far,
                    softness,
                    resampler: Resampler::Bilinear,
                })
            }
            _ => continue,
        };
        components.push(MaskComponent {
            shape,
            mode,
            opacity: 1.0,
            invert: false,
            feather,
            refine,
            smooth,
            contrast,
            shift,
        });
        subtract_next = false;
    }
    // An edge key and a refine read the pixels, in sRGB as a viewer sees
    // them.
    let space = components
        .iter()
        .any(|c| matches!(c.shape, MaskShape::Edges(_)) || c.refine.is_some())
        .then_some(GradeSpace::Encoded {
            space: ColorSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
        });
    Ok((!components.is_empty()).then_some(Mask {
        components,
        edge,
        invert: false,
        space,
    }))
}

/// The `N` comma-separated numbers after the flag at `args[i]`.
fn numbers_after<const N: usize>(
    args: &[String],
    i: usize,
    name: &str,
    shape: &str,
) -> Result<[f32; N], PixlError> {
    let spec = args.get(i + 1).map(String::as_str).unwrap_or("");
    let v: Option<Vec<f32>> = spec.split(',').map(|v| v.trim().parse().ok()).collect();
    v.and_then(|v| <[f32; N]>::try_from(v).ok())
        .ok_or_else(|| bad_flag(&format!("{name}: expected {shape}, got `{spec}`")))
}

/// `"x,y x,y x,y"` in normalised coordinates.
fn parse_points(spec: &str) -> Result<Vec<Point>, PixlError> {
    let mut points = Vec::new();
    for pair in spec.split_whitespace() {
        let (x, y) = pair.split_once(',').ok_or_else(|| {
            bad_flag(&format!(
                "--mask-polygon: expected `x,y` pairs separated by spaces, got `{pair}`"
            ))
        })?;
        let parse = |v: &str| {
            v.parse::<f32>()
                .map_err(|_| bad_flag(&format!("--mask-polygon: `{v}` is not a number")))
        };
        points.push(Point {
            x: parse(x)?,
            y: parse(y)?,
        });
    }
    Ok(points)
}

/// `a,b,c…` as numbers, exactly `n` of them.
fn numbers<T: std::str::FromStr>(
    args: &[String],
    name: &str,
    n: usize,
) -> Result<Option<Vec<T>>, PixlError> {
    let Some(text) = flag(args, name) else {
        return Ok(None);
    };
    let values: Option<Vec<T>> = text.split(',').map(|v| v.trim().parse().ok()).collect();
    match values {
        Some(v) if v.len() == n => Ok(Some(v)),
        _ => Err(bad_flag(&format!(
            "{name}: expected {n} comma-separated numbers, got `{text}`"
        ))),
    }
}

/// `--orient`, `--rotate` and `--crop`, when any is given. The rotation
/// resamples with `--resampler`.
fn framing_from_flags(args: &[String], resampler: Resampler) -> Result<Option<Framing>, PixlError> {
    let crop = numbers::<f32>(args, "--crop", 4)?.map(|c| CropRect {
        x: c[0],
        y: c[1],
        width: c[2],
        height: c[3],
    });
    let orient = flag(args, "--orient");
    let rotate = flag(args, "--rotate");
    let transform = transform_from_flags(args)?;
    if crop.is_none() && orient.is_none() && rotate.is_none() && transform.is_none() {
        return Ok(None);
    }
    let orientation = match orient {
        None => Orientation::Normal,
        Some(v) => v
            .parse()
            .ok()
            .and_then(Orientation::from_exif)
            .ok_or_else(|| bad_flag(&format!("--orient: expected 1-8, got `{v}`")))?,
    };
    Ok(Some(Framing {
        orientation,
        rotate_degrees: num(args, "--rotate", 0.0),
        rotate_resampler: resampler,
        crop,
        outside: if rotate.is_some() || transform.is_some() {
            Some(outside_from_flag(flag(args, "--outside"), "--outside")?)
        } else {
            None
        },
        transform,
    }))
}

/// `crop`, `transparent` or `refuse` (the default).
fn planes_from_flag(value: &str, name: &str) -> Result<ChannelPlanes, PixlError> {
    match value {
        "frame" => Ok(ChannelPlanes::Frame),
        "camera" => Ok(ChannelPlanes::Camera),
        other => Err(bad_flag(&format!(
            "{name}: expected frame or camera, got `{other}`"
        ))),
    }
}

fn outside_from_flag(value: Option<&str>, name: &str) -> Result<Outside, PixlError> {
    match value.unwrap_or("refuse") {
        "crop" => Ok(Outside::Crop),
        "transparent" => Ok(Outside::Transparent),
        "refuse" => Ok(Outside::Refuse),
        other => Err(bad_flag(&format!(
            "{name}: expected crop, transparent or refuse, got `{other}`"
        ))),
    }
}

/// The `--t-*` perspective flags, when any is given; `--focal` defaults to
/// 1 (a 43 mm-equivalent lens).
fn transform_from_flags(args: &[String]) -> Result<Option<Transform>, PixlError> {
    let named = [
        "--t-vertical",
        "--t-horizontal",
        "--t-rotate",
        "--t-aspect",
        "--t-scale",
        "--t-offset",
    ];
    if !named.iter().any(|n| flag(args, n).is_some()) {
        return Ok(None);
    }
    let offset = numbers::<f32>(args, "--t-offset", 2)?.unwrap_or(vec![0.0, 0.0]);
    Ok(Some(Transform {
        vertical: num(args, "--t-vertical", 0.0),
        horizontal: num(args, "--t-horizontal", 0.0),
        rotate: num(args, "--t-rotate", 0.0),
        focal: num(args, "--focal", 1.0),
        aspect: num(args, "--t-aspect", 0.0),
        scale: num(args, "--t-scale", 1.0),
        offset: Point {
            x: offset[0],
            y: offset[1],
        },
    }))
}

/// The `--lens-*` flags, when any is given.
fn lens_from_flags(args: &[String]) -> Result<Option<LensCorrection>, PixlError> {
    let unit = match flag(args, "--lens-unit").unwrap_or("shorter") {
        "shorter" => RadiusUnit::HalfShorterSide,
        "diagonal" => RadiusUnit::HalfDiagonal,
        "corner" => RadiusUnit::FarthestCorner,
        other => match other.strip_prefix("focal:").and_then(|v| v.split_once(',')) {
            Some((x, y)) => RadiusUnit::Focal {
                x: x.parse()
                    .map_err(|_| bad_flag("--lens-unit: focal:<x>,<y>"))?,
                y: y.parse()
                    .map_err(|_| bad_flag("--lens-unit: focal:<x>,<y>"))?,
            },
            None => {
                return Err(bad_flag(&format!(
                    "--lens-unit: expected shorter, diagonal, corner or focal:<x>,<y>, got `{other}`"
                )));
            }
        },
    };
    let geometry = LensGeometry {
        centre: Point { x: 0.5, y: 0.5 },
        unit,
    };
    let model = if let Some(v) = numbers::<f32>(args, "--lens-poly3", 1)? {
        Some(DistortionModel::Poly3 { k1: v[0] })
    } else if let Some(v) = numbers::<f32>(args, "--lens-poly5", 2)? {
        Some(DistortionModel::Poly5 { k1: v[0], k2: v[1] })
    } else if let Some(v) = numbers::<f32>(args, "--lens-ptlens", 3)? {
        Some(DistortionModel::PtLens {
            a: v[0],
            b: v[1],
            c: v[2],
        })
    } else if let Some(text) = flag(args, "--lens-fisheye") {
        // <projection>,<focal>: equidistant, equisolid, orthographic,
        // stereographic, or thoby (Lensfun's 1.47, 0.713).
        let (projection, focal) = text
            .split_once(',')
            .ok_or_else(|| bad_flag("--lens-fisheye: <projection>,<focal>"))?;
        Some(DistortionModel::Fisheye(Fisheye {
            projection: match projection {
                "equidistant" => FisheyeProjection::Equidistant,
                "equisolid" => FisheyeProjection::Equisolid,
                "orthographic" => FisheyeProjection::Orthographic,
                "stereographic" => FisheyeProjection::Stereographic,
                "thoby" => FisheyeProjection::Thoby {
                    k1: 1.47,
                    k2: 0.713,
                },
                other => {
                    return Err(bad_flag(&format!(
                        "--lens-fisheye: equidistant, equisolid, orthographic, stereographic or thoby, got `{other}`"
                    )));
                }
            },
            focal: focal
                .trim()
                .parse()
                .map_err(|_| bad_flag("--lens-fisheye: <projection>,<focal>"))?,
            polynomial: None,
        }))
    } else {
        numbers::<f32>(args, "--lens-rect", 6)?.map(|v| {
            DistortionModel::Rectilinear(WarpRectilinear {
                k0: v[0],
                k1: v[1],
                k2: v[2],
                k3: v[3],
                p1: v[4],
                p2: v[5],
            })
        })
    };
    let distortion = model.map(|model| Distortion {
        model,
        geometry,
        amount: num(args, "--lens-amount", 1.0),
        scale: num(args, "--lens-scale", 1.0),
    });
    let lens_planes = || match flag(args, "--lens-planes") {
        Some(text) => planes_from_flag(text, "--lens-planes"),
        None => Err(bad_flag(
            "--lens-planes frame|camera is required with --lens-ca and --flat-field",
        )),
    };
    let lateral_ca = match numbers::<f32>(args, "--lens-ca", 2)? {
        Some(v) => Some(LateralCa {
            model: LateralCaModel::Scale {
                red: v[0],
                blue: v[1],
            },
            geometry,
            amount: 1.0,
            planes: lens_planes()?,
        }),
        None => None,
    };
    let vignetting = match flag(args, "--lens-vignette") {
        None => None,
        Some(text) => {
            let k: Option<Vec<f32>> = text.split(',').map(|v| v.trim().parse().ok()).collect();
            Some(Vignetting {
                k: k.ok_or_else(|| {
                    bad_flag(&format!(
                        "--lens-vignette: expected comma-separated numbers, got `{text}`"
                    ))
                })?,
                apply: if present(args, "--lens-vignette-multiply") {
                    VignettingApply::Multiply
                } else {
                    VignettingApply::Divide
                },
                at: VignettingAt::Source,
                geometry,
                amount: 1.0,
            })
        }
    };
    // --flat-field <plane.png>[,multiply[,<full scale>]]: divided by default.
    let flat_field = match flag(args, "--flat-field") {
        None => None,
        Some(text) => {
            let mut parts = text.split(',');
            let plane = parts.next().unwrap_or("").to_string();
            let apply = match parts.next() {
                Some("multiply") => VignettingApply::Multiply,
                _ => VignettingApply::Divide,
            };
            let full_scale = match parts.next() {
                Some(v) => v.trim().parse().map_err(|_| {
                    bad_flag("--flat-field: <png>[,divide|multiply[,<full scale>]]")
                })?,
                None => 1.0,
            };
            Some(FlatField {
                plane: RasterRef::Png(plane),
                resampler: Resampler::Bilinear,
                apply,
                full_scale,
                amount: 1.0,
                planes: lens_planes()?,
            })
        }
    };
    if distortion.is_none() && lateral_ca.is_none() && vignetting.is_none() && flat_field.is_none()
    {
        return Ok(None);
    }
    let moves = distortion.is_some() || lateral_ca.is_some();
    let outside = outside_from_flag(flag(args, "--lens-outside"), "--lens-outside")?;
    Ok(Some(LensCorrection {
        distortion,
        lateral_ca,
        vignetting,
        outside: moves.then_some(outside),
        resampler: moves.then(|| kernel(flag(args, "--resampler").unwrap_or("lanczos3"))),
        flat_field,
    }))
}

fn region_from_flags(args: &[String]) -> Result<Option<Region>, PixlError> {
    Ok(numbers::<u32>(args, "--region", 5)?.map(|r| Region {
        x: r[0],
        y: r[1],
        width: r[2],
        height: r[3],
        margin: r[4],
    }))
}

/// The HDR working-space numbers, when the flags name them.
fn hdr_from_flags(args: &[String]) -> Option<HdrWorking> {
    let white = flag(args, "--hdr-white")?.parse().ok()?;
    Some(HdrWorking {
        reference_white_nits: white,
        peak_nits: num(args, "--hdr-peak", 1000.0),
        limit: limit_from_flags(args),
    })
}

/// `--overlay <png>,<x>,<y>,<width>,<opacity>`: one picture, normal blend,
/// Lanczos3, placed in fractions of the output.
fn overlay_from_flags(args: &[String]) -> Result<Option<Vec<Overlay>>, PixlError> {
    let Some(spec) = flag(args, "--overlay") else {
        return Ok(None);
    };
    let parts: Vec<&str> = spec.split(',').collect();
    let [path, x, y, width, opacity] = parts.as_slice() else {
        return Err(PixlError::invalid_public(
            "--overlay",
            "expects <png>,<x>,<y>,<width>,<opacity>",
        ));
    };
    let num = |s: &str| s.parse::<f32>().unwrap_or(f32::NAN);
    Ok(Some(vec![Overlay {
        source: RasterRef::Png(path.to_string()),
        rect: OverlayRect {
            x: num(x),
            y: num(y),
            width: num(width),
        },
        opacity: num(opacity),
        blend: Blend::NORMAL,
        resampler: Resampler::Lanczos3,
    }]))
}

/// `--sharpen-output <amount>,<radius>,<detail>,<masking>`, in sRGB.
fn output_sharpen_from_flags(args: &[String]) -> Result<Option<OutputSharpen>, PixlError> {
    Ok(
        numbers::<f32>(args, "--sharpen-output", 4)?.map(|v| OutputSharpen {
            space: GradeSpace::Encoded {
                space: ColorSpaceRef::Srgb,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            },
            sharpen: Sharpen {
                amount: v[0],
                radius: v[1],
                detail: v[2],
                masking: v[3],
            },
        }),
    )
}

/// `--measure output | working`, with this CLI's knobs:
/// 256 bins, the usual percentiles, clipping at the extremes, every pixel.
fn measure_from_flags(args: &[String]) -> Result<Option<Measure>, PixlError> {
    let Some(spec) = flag(args, "--measure") else {
        return Ok(None);
    };
    let (at, domain) = match spec {
        "output" => (MeasureAt::Output, AnalysisDomain::Encoded),
        "working" => (MeasureAt::Working, AnalysisDomain::Linear),
        other => {
            return Err(bad_flag(&format!(
                "--measure: expected output or working, got `{other}`"
            )));
        }
    };
    Ok(Some(Measure {
        at,
        domain,
        bins: 256,
        percentiles: vec![0.1, 1.0, 5.0, 50.0, 95.0, 99.0, 99.9],
        clip_low: 0.0,
        clip_high: 1.0,
        hue_bins: 12,
        stride: 1,
        transparent: TransparentPixels::Exclude,
        noise: false,
        scopes: None,
    }))
}

/// `--reconstruct <iterations>` with `--second-order`, `--fidelity` and
/// `--recon-chroma`: one `JpegReconstruct` step. The 0.5 and 500 weights are
/// this CLI's defaults, not the engine's — the engine has none.
fn enhance_from_flags(args: &[String]) -> Result<Option<Vec<EnhanceStep>>, PixlError> {
    let mut steps = Vec::new();
    if let Some(step) = reconstruct_from_flags(args)? {
        steps.push(step);
    }
    // The model the step runs on, as the --ai-* flags describe the runtime
    // (session threads 4, all optimisations, deterministic: this CLI's
    // choices, not the engine's).
    let model = |path: &str| {
        ModelRef::Onnx(OnnxModel {
            model_path: path.to_string(),
            runtime_library: flag(args, "--ai-runtime").unwrap_or("").to_string(),
            provider: ExecutionProvider::Cpu,
            session: SessionSpec {
                threads: num(args, "--ai-threads", 4),
                optimisation: GraphOptimisation::All,
                deterministic: true,
                intra_op_spinning: flag(args, "--ai-spin") == Some("on"),
                cpu_arena: flag(args, "--ai-arena") != Some("off"),
                dimensions: Vec::new(),
            },
        })
    };
    if let Some(path) = flag(args, "--restore") {
        let conditioning = match (
            flag(args, "--restore-sigma").and_then(|v| v.parse::<f32>().ok()),
            flag(args, "--restore-measured").and_then(|v| v.parse::<f32>().ok()),
        ) {
            (Some(value), _) => vec![Conditioning::Channel {
                value: ConditionValue::Stated { value },
            }],
            (None, Some(gain)) => vec![Conditioning::Channel {
                value: ConditionValue::MeasuredNoise { gain },
            }],
            (None, None) => Vec::new(),
        };
        steps.push(EnhanceStep::Model(EnhancerRef {
            model: model(path),
            model_space: ModelSpace::Srgb,
            input: TensorSpec::nchw_rgb_unit(flag(args, "--restore-in").unwrap_or("input")),
            output: TensorSpec::nchw_rgb_unit(flag(args, "--restore-out").unwrap_or("output")),
            tiling: ModelInput::Dynamic {
                tile: num(args, "--restore-tile", 256),
                overlap: num(args, "--restore-overlap", 32),
                multiple: num(args, "--restore-multiple", 8),
            },
            strength: num(args, "--restore-strength", 1.0),
            conditioning,
        }));
    }
    if let Some(path) = flag(args, "--pre-upscale") {
        steps.push(EnhanceStep::Upscale(UpscalerRef {
            model: model(path),
            model_space: ModelSpace::Srgb,
            input: TensorSpec::nchw_rgb_unit("input"),
            output: TensorSpec::nchw_rgb_unit("output"),
            scale: num(args, "--pre-upscale-scale", 4),
            tiling: ModelInput::Dynamic {
                tile: num(args, "--pre-upscale-tile", 256),
                overlap: num(args, "--pre-upscale-overlap", 24),
                multiple: num(args, "--pre-upscale-multiple", 1),
            },
            then: None,
            alpha: AlphaUpscale::Resample(Resampler::Lanczos3),
        }));
    }
    Ok((!steps.is_empty()).then_some(steps))
}

/// `--reconstruct <iterations>` with its knobs: one `JpegReconstruct` step.
fn reconstruct_from_flags(args: &[String]) -> Result<Option<EnhanceStep>, PixlError> {
    let Some(n) = flag(args, "--reconstruct") else {
        return Ok(None);
    };
    let iterations = n
        .parse()
        .map_err(|_| PixlError::invalid_public("--reconstruct", "expects a whole number"))?;
    let second_order = match flag(args, "--second-order") {
        Some(a) => a
            .parse()
            .map_err(|_| PixlError::invalid_public("--second-order", "expects a number"))?,
        None => 0.5,
    };
    let fidelity = match flag(args, "--fidelity") {
        Some(m) => m
            .parse()
            .map_err(|_| PixlError::invalid_public("--fidelity", "expects a number"))?,
        None => 500.0,
    };
    let chroma = match flag(args, "--recon-chroma") {
        None => None,
        Some("triangle") => Some(ChromaUpsample::Triangle),
        Some(spec) => {
            let parts: Vec<&str> = spec.split(':').collect();
            match parts.as_slice() {
                ["guided", r, e] => Some(ChromaUpsample::LumaGuided {
                    radius: r.parse().unwrap_or(0),
                    epsilon: e.parse().unwrap_or(f32::NAN),
                }),
                _ => {
                    return Err(PixlError::invalid_public(
                        "--recon-chroma",
                        "expects triangle or guided:<radius>:<epsilon>",
                    ));
                }
            }
        }
    };
    Ok(Some(EnhanceStep::JpegReconstruct(JpegReconstruct {
        iterations,
        second_order,
        fidelity,
        chroma,
    })))
}

/// `--limit clip` or `--limit rolloff:<knee>:<source max>`; a clip when absent
/// (this CLI's default, not the engine's — the engine has none).
fn limit_from_flags(args: &[String]) -> HdrLimit {
    let Some(spec) = flag(args, "--limit") else {
        return HdrLimit::Clip;
    };
    let parts: Vec<&str> = spec.split(':').collect();
    match parts.as_slice() {
        ["rolloff", knee, max] => HdrLimit::Rolloff {
            knee_nits: knee.parse().unwrap_or(f32::NAN),
            source_max_nits: max.parse().unwrap_or(f32::NAN),
        },
        _ => HdrLimit::Clip,
    }
}

fn print_profile(p: &CameraProfile) -> Result<(), PixlError> {
    let json = serde_json::to_string_pretty(p)
        .map_err(|e| PixlError::invalid_public("--profile-json", e.to_string()))?;
    println!("{json}");
    Ok(())
}

/// `--raw-colour pixl:<version>`: PIXL's camera database.
fn pixl_colour(value: &str) -> Option<Result<CameraColour, PixlError>> {
    let version = value.strip_prefix("pixl:")?;
    Some(
        version
            .parse()
            .map(|version| CameraColour::Pixl { version })
            .map_err(|_| {
                PixlError::invalid_public(
                    "--raw-colour",
                    format!("pixl:{version}: the database version is a number"),
                )
            }),
    )
}

/// `--raw-colour <profile.json>`: a stated camera profile, or
/// `pixl:<version>`; the file's own otherwise.
fn raw_colour(args: &[String]) -> Result<CameraColour, PixlError> {
    let Some(path) = flag(args, "--raw-colour") else {
        return Ok(CameraColour::Container);
    };
    if let Some(pixl) = pixl_colour(path) {
        return pixl;
    }
    let text = std::fs::read_to_string(path)
        .map_err(|e| PixlError::invalid_public("--raw-colour", format!("{path}: {e}")))?;
    serde_json::from_str(&text)
        .map(CameraColour::Stated)
        .map_err(|e| PixlError::invalid_public("--raw-colour", format!("{path}: {e}")))
}

fn grade_preset(path: &str) -> Result<Grade, PixlError> {
    let text = std::fs::read_to_string(path)
        .map_err(|e| PixlError::invalid_public("--grade", format!("{path}: {e}")))?;
    serde_json::from_str::<Grade>(&text)
        .map_err(|e| PixlError::invalid_public("--grade", format!("{path}: {e}")))
}

fn run_probe(args: &[String]) -> Result<(), PixlError> {
    let path = args
        .first()
        .ok_or_else(|| PixlError::invalid_public("path", "probe needs a file"))?;
    let info = probe(Source::Path(path.clone()))?;
    println!("format      {} ({:?})", info.format, info.input);
    println!("size        {}x{}", info.width, info.height);
    println!(
        "pixels      {} channels, {:?} storage, {} significant bits",
        info.channels, info.depth, info.bits
    );
    println!("bytes       {}", info.bytes);
    println!("colour      {} (from {:?})", info.color, info.color_source);
    if info.transfer.is_hdr() {
        println!("            HDR transfer — SDR sinks will refuse this source");
    }
    println!(
        "metadata    exif={} icc={} xmp={} cicp={} iptc={}",
        info.has_exif, info.has_icc, info.has_xmp, info.has_cicp, info.has_iptc
    );
    if let Some(peak) = info.peak_nits {
        println!("peak        {peak} cd/m² (stated by the file)");
    }
    if info.exif_orientation != 0 && info.exif_orientation != info.orientation {
        println!(
            "orientation {} (the file's EXIF tag says {}: the decoder applied it)",
            info.orientation, info.exif_orientation
        );
    } else {
        println!("orientation {}", info.orientation);
    }
    if let Some(w) = &info.as_shot_white {
        println!(
            "as shot     {:.0} K, tint {:+.4} (x {:.4} y {:.4})",
            w.temperature_kelvin, w.tint, w.x, w.y
        );
    }
    if let Some(p) = &info.camera_profile {
        let lights: Vec<String> = p
            .illuminants
            .iter()
            .map(|i| format!("{:?}", i.light))
            .collect();
        let forward = p.illuminants.iter().all(|i| i.forward_matrix.is_some());
        println!(
            "camera      {} ({} path)",
            lights.join(", "),
            if forward {
                "forward-matrix"
            } else {
                "colour-matrix"
            }
        );
        if present(args, "--profile-json") {
            print_profile(p)?;
        }
    }
    if let Some(c) = &info.camera_colour {
        let held = match &c.pixl_camera {
            Some(camera) => format!(
                "held by {} as {camera:?} (--raw-colour pixl:{})",
                c.pixl_versions
                    .iter()
                    .map(|v| format!("v{v}"))
                    .collect::<Vec<_>>()
                    .join(", "),
                c.pixl_versions.last().copied().unwrap_or(0)
            ),
            None => "in no version of PIXL's camera database".to_string(),
        };
        println!(
            "pixl colour {:?} {:?} ({:?}), {held}",
            c.make, c.model, c.form
        );
    }
    if let Some(g) = &info.gain_map {
        println!(
            "gain map    {:?} {}x{}x{}, headroom {} → {} stops (needs --gain-map)",
            g.kind,
            g.width,
            g.height,
            g.channels,
            g.base_headroom_stops
                .map_or("?".to_string(), |h| format!("{h:.3}")),
            g.alternate_headroom_stops
                .map_or("?".to_string(), |h| format!("{h:.3}")),
        );
    }
    if info.is_raw_mosaic {
        println!("            sensor mosaic — needs --raw develop|preview for pixel output");
    }
    if let Some(cfa) = info.raw_cfa {
        println!("cfa         {cfa:?}");
    }
    Ok(())
}

/// Tiny flag reader. Returns the value following `name`, if present.
/// A flag the caller has to fix, in the one shape this example can build.
fn kernel(name: &str) -> Resampler {
    match name {
        "nearest" => Resampler::Nearest,
        "bilinear" => Resampler::Bilinear,
        "catmullrom" => Resampler::CatmullRom,
        "ai" => Resampler::Ai,
        _ => Resampler::Lanczos3,
    }
}

fn input_from_flags(args: &[String]) -> Result<InputFormat, PixlError> {
    Ok(match flag(args, "--input").unwrap_or("jpeg") {
        "jpeg" | "jpg" => InputFormat::Jpeg,
        "png" => InputFormat::Png,
        "heif" | "heic" | "avif" => InputFormat::Heif,
        "jxl" => InputFormat::Jxl,
        "tiff" | "tif" => InputFormat::Tiff,
        "webp" => InputFormat::WebP,
        "raw" => InputFormat::Raw,
        "master-cache" => InputFormat::MasterCache,
        other => {
            return Err(PixlError::invalid_public(
                "--input",
                format!("unknown format {other}"),
            ));
        }
    })
}

fn provider_from_flags(args: &[String]) -> ExecutionProvider {
    match flag(args, "--ai-provider").unwrap_or("cpu") {
        // CoreML's options, as this CLI states them: every unit, the
        // ML Program format, full precision on the GPU.
        "coreml" => ExecutionProvider::CoreMl {
            units: CoreMlUnits::All,
            format: CoreMlFormat::MlProgram,
            static_shapes: false,
            low_precision_gpu: false,
            cache: None,
        },
        p if p.starts_with("cuda") => ExecutionProvider::Cuda {
            device: p.trim_start_matches("cuda:").parse().unwrap_or(0),
        },
        p if p.starts_with("directml") => ExecutionProvider::DirectMl {
            device: p.trim_start_matches("directml:").parse().unwrap_or(0),
        },
        _ => ExecutionProvider::Cpu,
    }
}

/// `r,g,b` as an `Rgb`.
fn rgb_flag(args: &[String], name: &str) -> Result<Option<Rgb>, PixlError> {
    let Some(v) = flag(args, name) else {
        return Ok(None);
    };
    let n: Vec<f32> = v.split(',').filter_map(|x| x.trim().parse().ok()).collect();
    match n[..] {
        [r, g, b] => Ok(Some(Rgb { r, g, b })),
        _ => Err(PixlError::invalid_public(
            name,
            format!("expected r,g,b, got {v}"),
        )),
    }
}

/// `--clone`, `--heal`, `--red-eye` and `--pet-eye` (with its
/// `--catchlight`s), in the order given.
fn retouch_from_flags(args: &[String]) -> Result<Option<Retouch>, PixlError> {
    let parse = |name: &str, text: &str, min: usize, max: usize| -> Result<Vec<f32>, PixlError> {
        let v: Option<Vec<f32>> = text.split(',').map(|v| v.trim().parse().ok()).collect();
        match v {
            Some(v) if (min..=max).contains(&v.len()) => Ok(v),
            _ => Err(bad_flag(&format!(
                "{name}: expected {min}–{max} comma-separated numbers, got `{text}`"
            ))),
        }
    };
    let pupil = |v: &[f32]| Ellipse {
        centre: Point { x: v[0], y: v[1] },
        radius_x: v[2],
        radius_y: v[2],
        rotate_degrees: 0.0,
    };
    // Every step's hole (or pupils) snapped to the picture's edges (Pass 127b).
    let refine = match flag(args, "--retouch-refine") {
        None => None,
        Some(spec) => Some(refine_from_flag(spec)?),
    };
    let mut steps = Vec::new();
    for (i, a) in args.iter().enumerate() {
        let Some(text) = args.get(i + 1) else {
            continue;
        };
        match a.as_str() {
            "--clone" | "--heal" => {
                let v = parse(a, text, 5, 6)?;
                let spot = Spot {
                    shape: SpotShape::Circle {
                        centre: Point { x: v[0], y: v[1] },
                        radius: v[2],
                    },
                    source_offset: Point { x: v[3], y: v[4] },
                    feather: Feather {
                        radius: v.get(5).copied().unwrap_or(0.0),
                        edge: FeatherEdge::Extend,
                    },
                    refine,
                    opacity: 1.0,
                };
                steps.push(if a == "--clone" {
                    RetouchStep::Clone(spot)
                } else {
                    RetouchStep::Heal(spot)
                });
            }
            "--fill" => {
                let v = parse(a, text, 3, 4)?;
                steps.push(RetouchStep::Fill(ContentFill {
                    shape: SpotShape::Circle {
                        centre: Point { x: v[0], y: v[1] },
                        radius: v[2],
                    },
                    feather: Feather {
                        radius: v.get(3).copied().unwrap_or(0.0),
                        edge: FeatherEdge::Extend,
                    },
                    refine,
                    opacity: 1.0,
                    source_area: None,
                    patch: num(args, "--fill-patch", 7),
                    iterations: num(args, "--fill-iterations", 5),
                    seed: num(args, "--fill-seed", 1),
                }));
            }
            "--remove" => {
                const HALF: Rgb = Rgb {
                    r: 0.5,
                    g: 0.5,
                    b: 0.5,
                };
                // MI-GAN's conventions (PIXL's export, the shipped
                // inpainter): image and mask 512 × 512, both images at mean
                // and std 0.5, mask 0 = fill. The CLI's defaults; the
                // engine has none.
                let v = parse(a, text, 3, 4)?;
                let model_path = flag(args, "--remove-model")
                    .ok_or_else(|| bad_flag("--remove needs --remove-model <inpainter.onnx>"))?;
                let runtime_library = flag(args, "--ai-runtime")
                    .ok_or_else(|| bad_flag("--remove needs --ai-runtime <onnxruntime library>"))?;
                let side = num(args, "--remove-grid", 512u32);
                steps.push(RetouchStep::Remove(AiRemove {
                    shape: SpotShape::Circle {
                        centre: Point { x: v[0], y: v[1] },
                        radius: v[2],
                    },
                    feather: Feather {
                        radius: v.get(3).copied().unwrap_or(0.0),
                        edge: FeatherEdge::Extend,
                    },
                    refine,
                    opacity: 1.0,
                    context: num(args, "--remove-context", 1.5),
                    model: InpainterRef {
                        model: ModelRef::Onnx(OnnxModel {
                            model_path: model_path.to_string(),
                            runtime_library: runtime_library.to_string(),
                            provider: ExecutionProvider::Cpu,
                            session: SessionSpec {
                                threads: num(args, "--ai-threads", 8),
                                optimisation: GraphOptimisation::All,
                                deterministic: true,
                                intra_op_spinning: flag(args, "--ai-spin") == Some("on"),
                                cpu_arena: flag(args, "--ai-arena") != Some("off"),
                                dimensions: Vec::new(),
                            },
                        }),
                        model_space: ModelSpace::Srgb,
                        input: TensorSpec {
                            mean: HALF,
                            std: HALF,
                            ..TensorSpec::nchw_rgb_unit("image")
                        },
                        mask: MaskTensor {
                            name: "mask".into(),
                            layout: TensorLayout::Nchw,
                            element: TensorElement::F32,
                            hole: 0.0,
                            keep: 1.0,
                        },
                        output: TensorSpec {
                            mean: HALF,
                            std: HALF,
                            ..TensorSpec::nchw_rgb_unit("output")
                        },
                        size: SegmentSize::Fixed {
                            width: side,
                            height: side,
                        },
                        fit: SegmentFit::Stretch,
                        resampler: Resampler::Lanczos3,
                    },
                }));
            }
            "--red-eye" => {
                let v = parse(a, text, 3, 5)?;
                steps.push(RetouchStep::RedEye(RedEye {
                    pupils: vec![pupil(&v)],
                    feather: Feather::NONE,
                    refine,
                    desaturate: v.get(3).copied().unwrap_or(1.0),
                    darken: v.get(4).copied().unwrap_or(0.3),
                }));
            }
            "--pet-eye" => {
                let v = parse(a, text, 3, 5)?;
                steps.push(RetouchStep::PetEye(PetEye {
                    pupils: vec![pupil(&v)],
                    feather: Feather::NONE,
                    refine,
                    amount: v.get(3).copied().unwrap_or(1.0),
                    pupil_level: v.get(4).copied().unwrap_or(0.05),
                    catchlights: Vec::new(),
                }));
            }
            "--catchlight" => {
                let v = parse(a, text, 3, 5)?;
                let Some(RetouchStep::PetEye(eye)) = steps.last_mut() else {
                    return Err(bad_flag(
                        "--catchlight: belongs to the --pet-eye before it, and the step before it is not one",
                    ));
                };
                eye.catchlights.push(Catchlight {
                    centre: Point { x: v[0], y: v[1] },
                    radius: v[2],
                    level: v.get(3).copied().unwrap_or(0.9),
                    feather: Feather {
                        radius: v.get(4).copied().unwrap_or(0.0),
                        edge: FeatherEdge::Zero,
                    },
                });
            }
            _ => {}
        }
    }
    if steps.is_empty() {
        return Ok(None);
    }
    let space = match flag(args, "--retouch-space").unwrap_or("srgb") {
        "srgb" => GradeSpace::Encoded {
            space: ColorSpaceRef::Srgb,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
        },
        "linear" => GradeSpace::LinearWorking,
        other => {
            return Err(bad_flag(&format!(
                "--retouch-space: expected srgb or linear, got `{other}`"
            )));
        }
    };
    Ok(Some(Retouch { space, steps }))
}

fn run_heal_source(args: &[String]) -> Result<(), PixlError> {
    let path = args
        .first()
        .ok_or_else(|| PixlError::invalid_public("path", "heal-source needs a file"))?;
    let input = input_from_flags(args)?;
    let spot = numbers::<f32>(args, "--spot", 3)?
        .ok_or_else(|| bad_flag("heal-source needs --spot <cx,cy,r>"))?;
    let raw = develop_or_preview(args, input)?;
    let orientation =
        Orientation::from_exif(num(args, "--orientation", 1)).unwrap_or(Orientation::Normal);
    let lens = lens_from_flags(args)?;
    let mut b = GraphBuilder::new();
    let (image, _) = b.source(
        &Source::Path(path.clone()),
        input,
        raw.as_ref(),
        None,
        orientation,
        lens.as_ref(),
        None,
    )?;
    let analysis = b.add(
        "analysis",
        NodeKind::ImageAnalysis(ImageAnalysisNode {
            analysis: ImageAnalysisKind::HealSource {
                shape: SpotShape::Circle {
                    centre: Point {
                        x: spot[0],
                        y: spot[1],
                    },
                    radius: spot[2],
                },
                feather: Feather {
                    radius: num(args, "--feather", 0.0),
                    edge: FeatherEdge::Extend,
                },
                refine: match flag(args, "--retouch-refine") {
                    None => None,
                    Some(spec) => Some(refine_from_flag(spec)?),
                },
                score: if present(args, "--texture") {
                    HealSourceScore::Texture
                } else {
                    HealSourceScore::Difference
                },
            },
        }),
        &[("image", image)],
    );
    let rendered = b.render(
        "analysis",
        analysis,
        num(args, "--threads", 4u32),
        limits_from_flags(args)?,
        Vec::new(),
        HashMap::new(),
    )?;
    let report: HealSourceReport = measurement_from(&rendered, "analysis")?;
    println!(
        "source: --heal {},{},{},{:.6},{:.6}  ({:+}, {:+}) px",
        spot[0],
        spot[1],
        spot[2],
        report.source_offset.x,
        report.source_offset.y,
        report.offset_x_px,
        report.offset_y_px
    );
    println!(
        "  score {:.3e} over {} ring px, {} candidate(s) on {}x{}; decode {} ms, search {} ms",
        report.score,
        report.ring_pixels,
        report.candidates,
        report.frame_width,
        report.frame_height,
        report.decode_ms,
        report.search_ms
    );
    Ok(())
}

/// The develop a DNG command names (`--raw develop|scene`, Develop by
/// default), with the default crop.
fn dng_develop(args: &[String]) -> Result<RawMode, PixlError> {
    Ok(match raw_mode(args)? {
        Some(mode) => mode,
        None => RawMode::Develop {
            scaling: true,
            demosaic: true,
            white_balance: true,
            calibrate: true,
            srgb_gamma: true,
            crop: DngCrop::Best,
            resolution: raw_resolution(args),
            colour: raw_colour(args)?,
            dng_opcodes: dng_opcodes(args)?,
        },
    })
}

fn run_dng_lens(args: &[String]) -> Result<(), PixlError> {
    let path = args
        .first()
        .ok_or_else(|| PixlError::invalid_public("path", "dng-lens needs a DNG"))?;
    let info = probe(Source::Path(path.clone()))?;
    let suggestion = dng_lens_correction(info, dng_develop(args)?)?;
    for line in &suggestion.lines {
        println!(
            "OpcodeList3 #{} {} ({}{}): {}",
            line.index,
            line.name,
            if line.optional {
                "optional"
            } else {
                "required"
            },
            if line.ran { ", carried" } else { "" },
            line.detail
        );
    }
    match &suggestion.lens {
        Some(lens) => println!("lens: {lens:#?}"),
        None => println!("lens: none (nothing to correct)"),
    }
    Ok(())
}

fn run_lateral_ca(args: &[String]) -> Result<(), PixlError> {
    let path = args
        .first()
        .ok_or_else(|| PixlError::invalid_public("path", "lateral-ca needs a file"))?;
    let input = input_from_flags(args)?;
    let model = match flag(args, "--model").unwrap_or("scale") {
        "scale" => LateralCaFit::Scale,
        "poly3" => LateralCaFit::Poly3,
        other => {
            return Err(bad_flag(&format!(
                "--model: expected scale or poly3, got `{other}`"
            )));
        }
    };
    let raw = match (input, flag(args, "--raw")) {
        (InputFormat::Raw, Some(_)) => raw_mode(args)?,
        (InputFormat::Raw, None) => Some(RawMode::Develop {
            scaling: true,
            demosaic: true,
            white_balance: true,
            calibrate: true,
            srgb_gamma: true,
            crop: DngCrop::Best,
            resolution: raw_resolution(args),
            colour: CameraColour::Container,
            dng_opcodes: dng_opcodes(args)?,
        }),
        _ => None,
    };
    let orientation =
        Orientation::from_exif(num(args, "--orientation", 1)).unwrap_or(Orientation::Normal);
    let planes = planes_from_flag(
        flag(args, "--planes").ok_or_else(|| bad_flag("--planes frame|camera is required"))?,
        "--planes",
    )?;
    let mut b = GraphBuilder::new();
    let (image, _) = b.source(
        &Source::Path(path.clone()),
        input,
        raw.as_ref(),
        None,
        orientation,
        None,
        None,
    )?;
    let analysis = b.add(
        "analysis",
        NodeKind::ImageAnalysis(ImageAnalysisNode {
            analysis: ImageAnalysisKind::LateralCa {
                geometry: LensGeometry {
                    centre: Point { x: 0.5, y: 0.5 },
                    unit: RadiusUnit::HalfDiagonal,
                },
                model,
                planes,
            },
        }),
        &[("image", image)],
    );
    let rendered = b.render(
        "analysis",
        analysis,
        num(args, "--threads", 4u32),
        limits_from_flags(args)?,
        Vec::new(),
        HashMap::new(),
    )?;
    let report: LateralCaReport = measurement_from(&rendered, "analysis")?;
    let planes = match report.lateral_ca.planes {
        ChannelPlanes::Frame => "frame",
        ChannelPlanes::Camera => "camera",
    };
    match &report.lateral_ca.model {
        LateralCaModel::Scale { red, blue } => {
            println!("lateral CA: --lens-ca {red:.6},{blue:.6} --lens-planes {planes}")
        }
        other => println!("lateral CA: {other:?}"),
    }
    println!(
        "  red {} point(s), {:.3} → {:.3} px; blue {} point(s), {:.3} → {:.3} px; decode {} ms, measure {} ms",
        report.red_points,
        report.red_before_px,
        report.red_after_px,
        report.blue_points,
        report.blue_before_px,
        report.blue_after_px,
        report.decode_ms,
        report.measure_ms
    );
    Ok(())
}

fn run_upright(args: &[String]) -> Result<(), PixlError> {
    let path = args
        .first()
        .ok_or_else(|| PixlError::invalid_public("path", "upright needs a file"))?;
    let input = input_from_flags(args)?;
    let mode = match flag(args, "--mode").unwrap_or("full") {
        "level" => UprightMode::Level,
        "vertical" => UprightMode::Vertical,
        "full" => UprightMode::Full,
        other => {
            return Err(bad_flag(&format!(
                "--mode: expected level, vertical or full, got `{other}`"
            )));
        }
    };
    let raw = develop_or_preview(args, input)?;
    let orientation =
        Orientation::from_exif(num(args, "--orientation", 1)).unwrap_or(Orientation::Normal);
    let lens = lens_from_flags(args)?;
    let focal = num(args, "--focal", 1.0);
    let mut b = GraphBuilder::new();
    let (image, _) = b.source(
        &Source::Path(path.clone()),
        input,
        raw.as_ref(),
        None,
        orientation,
        lens.as_ref(),
        None,
    )?;
    let analysis = b.add(
        "analysis",
        NodeKind::ImageAnalysis(ImageAnalysisNode {
            analysis: ImageAnalysisKind::Upright { mode, focal },
        }),
        &[("image", image)],
    );
    let rendered = b.render(
        "analysis",
        analysis,
        num(args, "--threads", 4u32),
        limits_from_flags(args)?,
        Vec::new(),
        HashMap::new(),
    )?;
    let report: UprightReport = measurement_from(&rendered, "analysis")?;
    let t = report.transform;
    println!(
        "upright {mode:?}: --t-vertical {:.3} --t-horizontal {:.3} --t-rotate {:.3} --focal {}",
        t.vertical, t.horizontal, t.rotate, t.focal
    );
    println!(
        "  {} segment(s) in the {}x{} frame; solved from {} vertical and {} horizontal line(s); decode {} ms, detect {} ms",
        report.segments_found,
        report.frame_width,
        report.frame_height,
        report.vertical.len(),
        report.horizontal.len(),
        report.decode_ms,
        report.detect_ms
    );
    Ok(())
}

fn run_segment(args: &[String]) -> Result<(), PixlError> {
    let source = args
        .first()
        .ok_or_else(|| PixlError::invalid_public("source", "segment needs an input path"))?;
    let prefix = args
        .get(1)
        .filter(|a| !a.starts_with("--"))
        .ok_or_else(|| PixlError::invalid_public("out", "segment needs an output prefix"))?;
    let input = input_from_flags(args)?;
    let imagenet = !present(args, "--unit") && rgb_flag(args, "--mean")?.is_none();
    let (mean, std) = if imagenet || present(args, "--imagenet") {
        (
            Rgb {
                r: 0.485,
                g: 0.456,
                b: 0.406,
            },
            Rgb {
                r: 0.229,
                g: 0.224,
                b: 0.225,
            },
        )
    } else if present(args, "--unit") {
        (
            Rgb {
                r: 0.0,
                g: 0.0,
                b: 0.0,
            },
            Rgb {
                r: 1.0,
                g: 1.0,
                b: 1.0,
            },
        )
    } else {
        (
            rgb_flag(args, "--mean")?.unwrap_or(Rgb {
                r: 0.0,
                g: 0.0,
                b: 0.0,
            }),
            rgb_flag(args, "--std")?.unwrap_or(Rgb {
                r: 1.0,
                g: 1.0,
                b: 1.0,
            }),
        )
    };
    let size = match (flag(args, "--size"), flag(args, "--longest")) {
        (_, Some(l)) => {
            let (n, m) = l.split_once(':').unwrap_or((l, "1"));
            SegmentSize::LongestSide {
                longest: n.parse().unwrap_or(0),
                multiple: m.parse().unwrap_or(0),
            }
        }
        (s, None) => {
            let (w, h) = s.unwrap_or("320x320").split_once('x').unwrap_or(("0", "0"));
            SegmentSize::Fixed {
                width: w.parse().unwrap_or(0),
                height: h.parse().unwrap_or(0),
            }
        }
    };
    let fit = match flag(args, "--letterbox") {
        Some(anchor) => SegmentFit::Letterbox {
            fill: rgb_flag(args, "--fill")?.unwrap_or(Rgb {
                r: 0.0,
                g: 0.0,
                b: 0.0,
            }),
            anchor: if anchor == "topleft" {
                LetterboxAnchor::TopLeft
            } else {
                LetterboxAnchor::Centre
            },
        },
        None => SegmentFit::Stretch,
    };
    let activation = match flag(args, "--activation").unwrap_or("minmax") {
        "none" => Activation::None,
        "sigmoid" => Activation::Sigmoid,
        "softmax" => Activation::Softmax,
        _ => Activation::MinMax,
    };
    let quantity = match flag(args, "--quantity").unwrap_or("coverage") {
        "depth" => PlaneQuantity::Depth,
        "disparity" => PlaneQuantity::Disparity,
        _ => PlaneQuantity::Coverage,
    };
    let mut planes = Vec::new();
    for (i, a) in args.iter().enumerate() {
        if a == "--plane" {
            let spec = args.get(i + 1).map(String::as_str).unwrap_or("");
            // `2+4+9:vegetation`: the classes summed into one plane.
            let (index, name) = spec.split_once(':').unwrap_or((spec, spec));
            planes.push(PlaneName {
                indices: index.split('+').map(|k| k.parse().unwrap_or(0)).collect(),
                name: name.to_string(),
            });
        }
    }
    if planes.is_empty() {
        planes.push(PlaneName {
            indices: vec![0],
            name: "subject".into(),
        });
    }
    let upsample = match flag(args, "--guided") {
        Some(g) => {
            let (r, e) = g.split_once(':').unwrap_or((g, "0.001"));
            PlaneUpsample::Guided {
                radius: r.parse().unwrap_or(0.0),
                epsilon: e.parse().unwrap_or(0.0),
            }
        }
        None => PlaneUpsample::Resample {
            kernel: kernel(flag(args, "--upsample").unwrap_or("bilinear")),
        },
    };
    let raw = develop_or_preview(args, input)?;
    let orientation =
        Orientation::from_exif(num(args, "--orientation", 1)).unwrap_or(Orientation::Normal);
    let lens = lens_from_flags(args)?;
    let region = flag(args, "--region").map(|r| {
        let v: Vec<u32> = r.split(',').map(|p| p.parse().unwrap_or(0)).collect();
        Region {
            x: v.first().copied().unwrap_or(0),
            y: v.get(1).copied().unwrap_or(0),
            width: v.get(2).copied().unwrap_or(0),
            height: v.get(3).copied().unwrap_or(0),
            margin: 0,
        }
    });
    let frame = SegmentFrame {
        region,
        segmenter: Segmenter::Classes(ClassSegmenter {
            model: ModelRef::Onnx(OnnxModel {
                model_path: flag(args, "--ai-model").unwrap_or("").to_string(),
                runtime_library: flag(args, "--ai-runtime").unwrap_or("").to_string(),
                provider: provider_from_flags(args),
                session: SessionSpec {
                    threads: num(args, "--ai-threads", 4),
                    optimisation: GraphOptimisation::All,
                    deterministic: true,
                    intra_op_spinning: flag(args, "--ai-spin") == Some("on"),
                    cpu_arena: flag(args, "--ai-arena") != Some("off"),
                    dimensions: Vec::new(),
                },
            }),
            model_space: ModelSpace::Srgb,
            input: TensorSpec {
                mean,
                std,
                ..TensorSpec::nchw_rgb_unit(flag(args, "--ai-in").unwrap_or("input.1"))
            },
            scale: if present(args, "--scale-unit") {
                InputScale::Unit
            } else {
                InputScale::ImageMax
            },
            size,
            fit,
            resampler: kernel(flag(args, "--resampler").unwrap_or("lanczos3")),
            outputs: vec![PlaneSource {
                tensor: flag(args, "--out-tensor").unwrap_or("1959").to_string(),
                layout: TensorLayout::Nchw,
                activation,
                quantity,
                planes,
            }],
        }),
        upsample,
        refine: match flag(args, "--plane-refine") {
            None => None,
            Some(spec) => Some(refine_from_flag(spec)?),
        },
        png: PlanePng {
            compression: PngCompression::Fast,
            filter: PngFilter::Adaptive,
        },
        bounds_at: flag(args, "--bounds").and_then(|t| t.parse().ok()),
        plane_longest: flag(args, "--plane-longest").and_then(|t| t.parse().ok()),
    };
    let mut b = GraphBuilder::new();
    let (image, _) = b.source(
        &Source::Path(source.clone()),
        input,
        raw.as_ref(),
        None,
        orientation,
        lens.as_ref(),
        None,
    )?;
    let analysis = b.add(
        "analysis",
        NodeKind::ImageAnalysis(ImageAnalysisNode {
            analysis: ImageAnalysisKind::Segment(frame),
        }),
        &[("image", image)],
    );
    let rendered = b.render(
        "analysis",
        analysis,
        threads(args),
        limits_from_flags(args)?,
        Vec::new(),
        HashMap::new(),
    )?;
    let report: SegmentReport = measurement_from(&rendered, "analysis")?;
    println!(
        "{}: {}×{} frame, grid {}×{} (content {}×{} at {},{}), {}",
        report.model,
        report.frame_width,
        report.frame_height,
        report.grid_width,
        report.grid_height,
        report.content.width,
        report.content.height,
        report.content.x,
        report.content.y,
        report.model_space
    );
    println!(
        "  clipped on the way in {}, divisor {:?}; decode {} ms, load {} ms, model {} ms, planes {} ms ({}×{})",
        report.input_clipped,
        report.input_divisor,
        report.decode_ms,
        report.model_load_ms,
        report.model_ms,
        report.planes_ms,
        report.plane_width,
        report.plane_height
    );
    for p in &report.planes {
        let path = format!("{prefix}-{}.png", p.name);
        write_file(&path, &p.png)?;
        println!(
            "  {} ({}[{}]): coverage {:.2}%, raw {:.4}–{:.4}, clamped {}{} → {path}",
            p.name,
            p.tensor,
            p.indices
                .iter()
                .map(u32::to_string)
                .collect::<Vec<_>>()
                .join("+"),
            p.coverage * 100.0,
            p.raw_min,
            p.raw_max,
            p.clamped,
            bounds_text(p.bounds, report.frame_width, report.frame_height)
        );
    }
    Ok(())
}

fn run_faces(args: &[String]) -> Result<(), PixlError> {
    let source = args
        .first()
        .ok_or_else(|| PixlError::invalid_public("source", "faces needs an input path"))?;
    let input = input_from_flags(args)?;
    let model_ref = |path: &str| {
        ModelRef::Onnx(OnnxModel {
            model_path: path.to_string(),
            runtime_library: flag(args, "--ai-runtime").unwrap_or("").to_string(),
            provider: provider_from_flags(args),
            session: SessionSpec {
                threads: num(args, "--ai-threads", 4),
                optimisation: GraphOptimisation::All,
                deterministic: true,
                intra_op_spinning: flag(args, "--ai-spin") == Some("on"),
                cpu_arena: flag(args, "--ai-arena") != Some("off"),
                dimensions: Vec::new(),
            },
        })
    };
    let region = flag(args, "--region").map(|r| {
        let v: Vec<u32> = r.split(',').map(|p| p.parse().unwrap_or(0)).collect();
        Region {
            x: v.first().copied().unwrap_or(0),
            y: v.get(1).copied().unwrap_or(0),
            width: v.get(2).copied().unwrap_or(0),
            height: v.get(3).copied().unwrap_or(0),
            margin: 0,
        }
    });
    let raw = match input {
        InputFormat::Raw => Some(RawMode::EmbeddedPreview),
        _ => None,
    };
    let orientation =
        Orientation::from_exif(num(args, "--orientation", 1)).unwrap_or(Orientation::Normal);
    let frame = FacesFrame {
        region,
        detector: FaceDetector {
            model: model_ref(flag(args, "--ai-model").unwrap_or("")),
            decoder: FaceDecoder::YuNet2023,
            model_space: ModelSpace::Srgb,
            grid: num(args, "--grid", 640),
            resampler: kernel(flag(args, "--resampler").unwrap_or("bilinear")),
            score: num(args, "--score", 0.9),
            nms_iou: num(args, "--nms", 0.3),
            top_k: num(args, "--top-k", 5000),
            max_faces: num(args, "--max-faces", 64),
        },
        landmarks: flag(args, "--landmarks").map(|m| FaceLandmarker {
            model: model_ref(m),
            decoder: LandmarkDecoder::FaceMeshV2,
            crop_scale: num(args, "--crop-scale", 1.5),
            blendshapes: flag(args, "--blendshapes").map(model_ref),
        }),
    };
    let mut b = GraphBuilder::new();
    let (image, _) = b.source(
        &Source::Path(source.clone()),
        input,
        raw.as_ref(),
        None,
        orientation,
        None,
        None,
    )?;
    let analysis = b.add(
        "analysis",
        NodeKind::ImageAnalysis(ImageAnalysisNode {
            analysis: ImageAnalysisKind::Faces(frame),
        }),
        &[("image", image)],
    );
    let rendered = b.render(
        "analysis",
        analysis,
        threads(args),
        limits_from_flags(args)?,
        Vec::new(),
        HashMap::new(),
    )?;
    let report: FaceReport = measurement_from(&rendered, "analysis")?;
    println!(
        "{}: {}×{} frame, shown {}×{} at {},{} on a {}² grid, {} candidates, {} face(s); decode {} ms, load {} ms, detector {} ms, landmarks {} ms, blendshapes {} ms",
        report.detector,
        report.frame_width,
        report.frame_height,
        report.shown.width,
        report.shown.height,
        report.shown.x,
        report.shown.y,
        report.grid,
        report.candidates,
        report.faces.len(),
        report.decode_ms,
        report.model_load_ms,
        report.detector_ms,
        report.landmarks_ms,
        report.blendshapes_ms
    );
    for (i, f) in report.faces.iter().enumerate() {
        println!(
            "  face {i}: score {:.4}, box {:.1},{:.1} {:.1}×{:.1}, eyes ({:.1},{:.1}) ({:.1},{:.1})",
            f.score,
            f.bounds[0],
            f.bounds[1],
            f.bounds[2],
            f.bounds[3],
            f.keypoints[0][0],
            f.keypoints[0][1],
            f.keypoints[1][0],
            f.keypoints[1][1]
        );
        if let Some(c) = f.crop {
            println!(
                "    crop: centre {:.1},{:.1}, side {:.1}, turned {:.2}°; {} landmarks",
                c.centre[0],
                c.centre[1],
                c.side,
                c.rotation.to_degrees(),
                f.landmarks.as_ref().map_or(0, Vec::len)
            );
        }
        if let Some(b) = &f.blendshapes {
            let pick = |n: &str| b.iter().find(|s| s.name == n).map_or(f32::NAN, |s| s.score);
            println!(
                "    eyeBlinkLeft {:.3}, eyeBlinkRight {:.3}, jawOpen {:.3} (blink unmeasured; its side unverified)",
                pick("eyeBlinkLeft"),
                pick("eyeBlinkRight"),
                pick("jawOpen")
            );
        }
    }
    Ok(())
}

/// `, bounds …` for a plane's bounds, in pixels and as a normalised box.
fn bounds_text(b: Option<MaskBounds>, w: u32, h: u32) -> String {
    match b {
        Some(b) => format!(
            ", bounds {}×{} at {},{} (box {:.4},{:.4},{:.4},{:.4})",
            b.width,
            b.height,
            b.x,
            b.y,
            b.x as f64 / w as f64,
            b.y as f64 / h as f64,
            b.width as f64 / w as f64,
            b.height as f64 / h as f64
        ),
        None => String::new(),
    }
}

fn model_from_flags(args: &[String], path_flag: &str) -> ModelRef {
    ModelRef::Onnx(OnnxModel {
        model_path: flag(args, path_flag).unwrap_or("").to_string(),
        runtime_library: flag(args, "--ai-runtime").unwrap_or("").to_string(),
        provider: provider_from_flags(args),
        session: SessionSpec {
            threads: num(args, "--ai-threads", 4),
            optimisation: GraphOptimisation::All,
            deterministic: true,
            intra_op_spinning: flag(args, "--ai-spin") == Some("on"),
            cpu_arena: flag(args, "--ai-arena") != Some("off"),
            dimensions: Vec::new(),
        },
    })
}

/// A file written whole or not at all, as the engine writes a `Sink::Path`
/// (its `atomic_write`, Pass 114; a copy, so the public surface doesn't grow
/// for a helper): a temp beside the target, flushed, renamed over it; the
/// temp removed on any error. A symbolic link is written through; a
/// read-only file is refused.
fn write_file(path: &str, bytes: &[u8]) -> Result<(), PixlError> {
    use std::io::Write;
    let io = |e: &dyn std::fmt::Display| PixlError::Io {
        path: path.to_string(),
        detail: e.to_string(),
    };
    let mut target = std::path::PathBuf::from(path);
    if std::fs::symlink_metadata(&target).is_ok_and(|m| m.file_type().is_symlink()) {
        target = std::fs::canonicalize(&target).map_err(|e| io(&e))?;
    }
    let carried = match std::fs::metadata(&target) {
        Ok(m) if m.is_dir() || m.permissions().readonly() => {
            return Err(io(&"a directory or a read-only file"));
        }
        Ok(m) => Some(m.permissions()),
        Err(_) => None,
    };
    let name = target
        .file_name()
        .ok_or_else(|| io(&"the path names no file"))?;
    let dir = match target.parent() {
        Some(d) if !d.as_os_str().is_empty() => d.to_path_buf(),
        _ => std::path::PathBuf::from("."),
    };
    let (temp, mut file) = (0..16)
        .find_map(|n| {
            let mut temp_name = std::ffi::OsString::from(".");
            temp_name.push(name);
            temp_name.push(format!(".pixl-{}-{n}.tmp", std::process::id()));
            let temp = dir.join(temp_name);
            std::fs::OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&temp)
                .ok()
                .map(|f| (temp, f))
        })
        .ok_or_else(|| io(&"no temp file could be made beside it"))?;
    let written = (|| {
        file.write_all(bytes)?;
        if let Some(p) = carried {
            file.set_permissions(p)?;
        }
        file.sync_all()?;
        drop(file);
        std::fs::rename(&temp, &target)
    })();
    written.map_err(|e| {
        let _ = std::fs::remove_file(&temp);
        io(&e)
    })
}

fn run_embed(args: &[String]) -> Result<(), PixlError> {
    let source = args
        .first()
        .ok_or_else(|| PixlError::invalid_public("source", "embed needs an input path"))?;
    let out = args
        .get(1)
        .filter(|a| !a.starts_with("--"))
        .ok_or_else(|| PixlError::invalid_public("out", "embed needs an output path"))?;
    let input = input_from_flags(args)?;
    let (w, h) = flag(args, "--size")
        .unwrap_or("1024x1024")
        .split_once('x')
        .unwrap_or(("0", "0"));
    let raw = develop_or_preview(args, input)?;
    let orientation =
        Orientation::from_exif(num(args, "--orientation", 1)).unwrap_or(Orientation::Normal);
    let lens = lens_from_flags(args)?;
    let encoder = PromptEncoder {
        model: model_from_flags(args, "--encoder"),
        model_space: ModelSpace::Srgb,
        input: TensorSpec {
            mean: Rgb {
                r: 0.485,
                g: 0.456,
                b: 0.406,
            },
            std: Rgb {
                r: 0.229,
                g: 0.224,
                b: 0.225,
            },
            ..TensorSpec::nchw_rgb_unit(flag(args, "--ai-in").unwrap_or("image"))
        },
        scale: InputScale::Unit,
        size: SegmentSize::Fixed {
            width: w.parse().unwrap_or(0),
            height: h.parse().unwrap_or(0),
        },
        fit: SegmentFit::Stretch,
        resampler: kernel(flag(args, "--resampler").unwrap_or("bilinear")),
        embedding: flag(args, "--embed-tensors")
            .unwrap_or("high_res_feats_0,high_res_feats_1,image_embed")
            .split(',')
            .map(str::to_string)
            .collect(),
    };
    let mut b = GraphBuilder::new();
    let (image, _) = b.source(
        &Source::Path(source.clone()),
        input,
        raw.as_ref(),
        None,
        orientation,
        lens.as_ref(),
        None,
    )?;
    let analysis = b.add(
        "analysis",
        NodeKind::ImageAnalysis(ImageAnalysisNode {
            analysis: ImageAnalysisKind::PromptEmbedding {
                encoder,
                guide: present(args, "--guide"),
            },
        }),
        &[("image", image)],
    );
    let rendered = b.render(
        "analysis",
        analysis,
        threads(args),
        limits_from_flags(args)?,
        Vec::new(),
        HashMap::new(),
    )?;
    let embedding = embedding_from(&rendered, "analysis")?;
    let p = embedding.provenance();
    let bytes = embedding.to_bytes();
    write_file(out, &bytes)?;
    if let Some(r) = embedding.report() {
        println!(
            "{}: {}×{} frame on a {}×{} grid, {}",
            r.model, p.frame_width, p.frame_height, p.grid_width, p.grid_height, p.model_space
        );
        println!(
            "  decode {} ms, hash {} ms, load {} ms, encoder {} ms; clipped on the way in {}",
            r.decode_ms, r.hash_ms, r.model_load_ms, r.model_ms, r.input_clipped
        );
    }
    println!("  encoder {}", p.encoder);
    for t in &p.tensors {
        println!("  {} {:?}", t.name, t.shape);
    }
    println!(
        "  {} bytes{} → {out}",
        bytes.len(),
        if p.guide { " (with the guide)" } else { "" }
    );
    Ok(())
}

struct EmbeddingPlugin(Arc<PromptEmbedding>);

impl PluginOp for EmbeddingPlugin {
    fn build(&self, _params: &serde_json::Value) -> Result<Arc<dyn Op>, PixlError> {
        Ok(Arc::new(EmbeddingOp(self.0.clone())))
    }
}

struct EmbeddingOp(Arc<PromptEmbedding>);

impl Op for EmbeddingOp {
    fn ports(&self) -> Vec<PortSpec> {
        Vec::new()
    }

    fn output(&self) -> ValueType {
        ValueType::Measurement
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn eval(&self, _cx: &mut EvalCx, _inputs: &Inputs) -> Result<Value, PixlError> {
        Ok(Value::Measurement(
            self.0.clone() as Arc<dyn std::any::Any + Send + Sync>
        ))
    }
}

fn segment_prompt_graph(
    mut request: PromptSegmentRequest,
    embedding: Arc<PromptEmbedding>,
    sessions: Vec<Arc<ModelSession>>,
) -> Result<PromptSegmentReport, PixlError> {
    let threads = request.threads;
    request.embedding = None;
    request.sessions = Vec::new();
    request.cancel = None;
    let mut b = GraphBuilder::new();
    let embed = b.add(
        "embedding",
        NodeKind::Plugin(PluginNode {
            id: "embedding".into(),
            params: serde_json::json!({}),
        }),
        &[],
    );
    let segment = b.add(
        "prompt",
        NodeKind::PromptSegment(PromptSegmentNode { request }),
        &[("embedding", embed)],
    );
    let mut plugins: HashMap<String, Arc<dyn PluginOp>> = HashMap::new();
    plugins.insert(
        "embedding".into(),
        Arc::new(EmbeddingPlugin(embedding)) as Arc<dyn PluginOp>,
    );
    let report = b.render("result", segment, threads, None, sessions, plugins)?;
    measurement_from(&report, "result")
}

fn run_prompt(args: &[String]) -> Result<(), PixlError> {
    let from = args
        .first()
        .ok_or_else(|| PixlError::invalid_public("embedding", "prompt needs an embedding file"))?;
    let prefix = args
        .get(1)
        .filter(|a| !a.starts_with("--"))
        .ok_or_else(|| PixlError::invalid_public("out", "prompt needs an output prefix"))?;
    let read = |path: &str| {
        std::fs::read(path).map_err(|e| PixlError::Io {
            path: path.to_string(),
            detail: e.to_string(),
        })
    };
    let embedding = PromptEmbedding::from_bytes(read(from)?)?;
    let made = embedding.provenance();
    let rect = numbers::<f32>(args, "--rect", 4)?.map(|v| CropRect {
        x: v[0],
        y: v[1],
        width: v[2],
        height: v[3],
    });
    let mut points = Vec::new();
    for (i, a) in args.iter().enumerate() {
        if a == "--point" {
            let spec = args.get(i + 1).map(String::as_str).unwrap_or("");
            let parts: Vec<&str> = spec.split(',').collect();
            let at = |k: usize| parts.get(k).and_then(|v| v.trim().parse::<f32>().ok());
            let (Some(x), Some(y)) = (at(0), at(1)) else {
                return Err(bad_flag(&format!(
                    "--point: expected x,y[,bg], got `{spec}`"
                )));
            };
            points.push(PromptPoint {
                at: Point { x, y },
                label: if parts.get(2) == Some(&"bg") {
                    PointLabel::Background
                } else {
                    PointLabel::Foreground
                },
            });
        }
    }
    let mask_input = match flag(args, "--mask") {
        Some(path) => Some(
            read(path)?
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
                .collect(),
        ),
        None => None,
    };
    let decoder = PromptDecoder {
        model: model_from_flags(args, "--decoder"),
        encoder: flag(args, "--encoder-sha").map_or_else(
            || made.encoder.clone(),
            |sha256| ModelIdentity::File {
                sha256: sha256.to_string(),
            },
        ),
        point_coords: "point_coords".into(),
        point_labels: "point_labels".into(),
        mask_input: "mask_input".into(),
        has_mask_input: "has_mask_input".into(),
        masks: "masks".into(),
        iou_predictions: "iou_predictions".into(),
    };
    let candidates = match flag(args, "--candidates").unwrap_or("best") {
        "all" => Candidates::All,
        "best" => Candidates::HighestPredictedIou,
        k => Candidates::Index(k.parse().unwrap_or(0)),
    };
    let upsample = match flag(args, "--guided") {
        Some(g) => {
            let (r, e) = g.split_once(':').unwrap_or((g, "0.001"));
            PlaneUpsample::Guided {
                radius: r.parse().unwrap_or(0.0),
                epsilon: e.parse().unwrap_or(0.0),
            }
        }
        None => PlaneUpsample::Resample {
            kernel: kernel(flag(args, "--upsample").unwrap_or("bilinear")),
        },
    };
    let repeat: u32 = num(args, "--repeat", 1);
    let sessions = if repeat > 1 {
        let s = ModelSession::load(decoder.model.clone(), None)?;
        println!("decoder session loaded in {} ms", s.load_ms());
        vec![s]
    } else {
        Vec::new()
    };
    let request = PromptSegmentRequest {
        embedding: None,
        decoder,
        prompt: Prompt {
            rect,
            points,
            mask_input,
        },
        candidates,
        activation: if flag(args, "--activation") == Some("none") {
            Activation::None
        } else {
            Activation::Sigmoid
        },
        upsample,
        bounds_at: flag(args, "--bounds").and_then(|t| t.parse().ok()),
        png: PlanePng {
            compression: PngCompression::Fast,
            filter: PngFilter::Adaptive,
        },
        threads: threads(args),
        sessions: Vec::new(),
        plane_longest: flag(args, "--plane-longest").and_then(|t| t.parse().ok()),
        cancel: None,
    };
    let mut report = segment_prompt_graph(request.clone(), embedding.clone(), sessions.clone())?;
    for i in 1..repeat {
        let started = std::time::Instant::now();
        report = segment_prompt_graph(request.clone(), embedding.clone(), sessions.clone())?;
        println!(
            "  decode {i}: {} ms (decoder {} ms, planes {} ms, waited {:?} ms)",
            started.elapsed().as_millis(),
            report.model_ms,
            report.planes_ms,
            report.session_wait_ms
        );
    }
    println!(
        "{}: {}×{} frame, {} points fed{}, load {} ms, decoder {} ms, planes {} ms ({}×{})",
        report.model,
        report.frame_width,
        report.frame_height,
        report.fed.len(),
        if report.mask_input {
            " with a previous answer"
        } else {
            ""
        },
        report.model_load_ms,
        report.model_ms,
        report.planes_ms,
        report.plane_width,
        report.plane_height
    );
    for p in &report.planes {
        let path = format!("{prefix}-c{}.png", p.candidate);
        write_file(&path, &p.png)?;
        let logits: Vec<u8> = p.logits.iter().flat_map(|v| v.to_le_bytes()).collect();
        write_file(&format!("{prefix}-c{}.logits", p.candidate), &logits)?;
        println!(
            "  candidate {} (predicted IoU {:.3}): coverage {:.2}%, logits {:.2}–{:.2} on {}×{}{} → {path}",
            p.candidate,
            p.predicted_iou,
            p.coverage * 100.0,
            p.raw_min,
            p.raw_max,
            p.logits_width,
            p.logits_height,
            bounds_text(p.bounds, report.frame_width, report.frame_height)
        );
    }
    Ok(())
}

fn bad_flag(detail: &str) -> PixlError {
    PixlError::Grade {
        stage: "command line".into(),
        detail: detail.to_string(),
    }
}

/// `--limits <max pixels>,<max side>`: the request's size cap; none without it.
fn limits_from_flags(args: &[String]) -> Result<Option<Limits>, PixlError> {
    let Some(v) = flag(args, "--limits") else {
        return Ok(None);
    };
    let bad = || {
        PixlError::invalid_public(
            "--limits",
            format!("expected <max pixels>,<max side>, got {v}"),
        )
    };
    let (pixels, side) = v.split_once(',').ok_or_else(bad)?;
    Ok(Some(Limits {
        max_pixels: pixels.parse().map_err(|_| bad())?,
        max_side: side.parse().map_err(|_| bad())?,
    }))
}

fn flag<'a>(args: &'a [String], name: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
}

fn present(args: &[String], name: &str) -> bool {
    args.iter().any(|a| a == name)
}

/// `--raw develop | scene | preview`, with the Scene develop's own flags:
/// `--highlights clip|unclipped|blend|opposed` (clip by default here — the
/// engine has no default, the CLI picks one), `--raw-wb <kelvin>,<tint>`
/// (as shot otherwise) and `--raw-denoise <luminance>,<color>`.
/// `--raw-half`: develop one pixel per cell of the colour filter array
/// (each colour the mean of its photosites; no demosaic), half the size.
fn raw_resolution(args: &[String]) -> RawResolution {
    if present(args, "--raw-half") {
        RawResolution::Cell
    } else {
        RawResolution::Full
    }
}

/// `--dng-opcodes <list1>,<list2>`: `apply` or `skip` for each of a DNG's
/// OpcodeList1 and OpcodeList2 (both applied by default here — the engine
/// has no default, the CLI picks one).
fn dng_opcodes(args: &[String]) -> Result<DngOpcodes, PixlError> {
    let Some(v) = flag(args, "--dng-opcodes") else {
        return Ok(DngOpcodes::APPLY);
    };
    let one = |s: Option<&str>| match s {
        Some("apply") => Ok(OpcodeUse::Apply),
        Some("skip") => Ok(OpcodeUse::Skip),
        _ => Err(bad_flag("--dng-opcodes takes <apply|skip>,<apply|skip>")),
    };
    let mut parts = v.split(',');
    Ok(DngOpcodes {
        list1: one(parts.next())?,
        list2: one(parts.next())?,
    })
}

fn raw_mode(args: &[String]) -> Result<Option<RawMode>, PixlError> {
    let Some(mode) = flag(args, "--raw") else {
        return Ok(None);
    };
    Ok(match mode {
        "develop" => {
            let off: Vec<&str> = flag(args, "--raw-off")
                .map(|v| v.split(',').collect())
                .unwrap_or_default();
            Some(RawMode::Develop {
                scaling: !off.contains(&"scaling"),
                demosaic: !off.contains(&"demosaic"),
                white_balance: !off.contains(&"wb"),
                calibrate: !off.contains(&"calibrate"),
                srgb_gamma: !present(args, "--raw-linear"),
                crop: DngCrop::Best,
                resolution: raw_resolution(args),
                colour: raw_colour(args)?,
                dng_opcodes: dng_opcodes(args)?,
            })
        }
        "scene" => Some(RawMode::Scene {
            white_balance: match flag(args, "--raw-wb") {
                Some(v) => {
                    let n: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                    RawWhiteBalance::Stated {
                        temperature_kelvin: n.first().copied().unwrap_or(6504.0),
                        tint: n.get(1).copied().unwrap_or(0.0),
                    }
                }
                None => RawWhiteBalance::AsShot,
            },
            highlights: match flag(args, "--highlights").unwrap_or("clip") {
                "unclipped" => Highlights::Unclipped,
                "blend" => Highlights::Blend,
                "opposed" => Highlights::InpaintOpposed,
                "diffused" => Highlights::Diffused,
                _ => Highlights::Clip,
            },
            crop: DngCrop::Best,
            denoise: flag(args, "--raw-denoise").map(|v| {
                let n: Vec<f32> = v.split(',').filter_map(|x| x.parse().ok()).collect();
                Denoise {
                    luminance: n.first().copied().unwrap_or(0.5),
                    luminance_detail: 0.5,
                    color: n.get(1).copied().unwrap_or(0.5),
                    color_detail: 0.5,
                    reach: n.get(2).copied().unwrap_or(DENOISE_REACH),
                }
            }),
            resolution: raw_resolution(args),
            colour: raw_colour(args)?,
            dng_opcodes: dng_opcodes(args)?,
            mosaic_denoise: None,
            demosaic: match flag(args, "--demosaic") {
                Some("ahd") => pixl_engine::SceneDemosaic::Ahd,
                _ => pixl_engine::SceneDemosaic::Classic,
            },
        }),
        "preview" => Some(RawMode::EmbeddedPreview),
        _ => None,
    })
}

/// `--matrix 601|709|2020|identity` for the HEIF sinks: BT.601 unless named
/// (the engine has no default; this CLI picks libheif's old one).
fn matrix(args: &[String]) -> YCbCrMatrix {
    match flag(args, "--matrix").unwrap_or("601") {
        "709" => YCbCrMatrix::Bt709,
        "2020" => YCbCrMatrix::Bt2020Ncl,
        "identity" | "gbr" => YCbCrMatrix::Identity,
        _ => YCbCrMatrix::Bt601,
    }
}

/// `--tonemap-mode` / `--sdr-mode`: what an operator's curve is applied to
/// (per-channel, this CLI's choice; the engine has none).
fn tone_map_mode(args: &[String], name: &str) -> ToneMapMode {
    match flag(args, name).unwrap_or("per-channel") {
        "max-rgb" | "maxrgb" => ToneMapMode::MaxRgb,
        "luminance" | "luma" => ToneMapMode::Luminance,
        _ => ToneMapMode::PerChannel,
    }
}

/// A named space on the command line.
fn space(name: &str) -> Option<ColorSpaceRef> {
    Some(match name {
        "srgb" => ColorSpaceRef::Srgb,
        "p3" | "displayp3" => ColorSpaceRef::DisplayP3,
        "adobergb" => ColorSpaceRef::AdobeRgb,
        "rec2020" => ColorSpaceRef::Rec2020,
        "pq" | "rec2100pq" => ColorSpaceRef::Rec2100Pq,
        "hlg" | "rec2100hlg" => ColorSpaceRef::Rec2100Hlg,
        "lineargb" | "linear" => ColorSpaceRef::LinearSrgb,
        "pixlrgb" => ColorSpaceRef::PixlRgb,
        "linear-pixlrgb" | "linearpixlrgb" => ColorSpaceRef::LinearPixlRgb,
        "linear-p3" | "linear-display-p3" | "lineardisplayp3" => ColorSpaceRef::LinearDisplayP3,
        "grey" | "gray" => ColorSpaceRef::GenericGray22,
        "acescct" => ColorSpaceRef::AcesCct,
        "davinci" | "davinci-intermediate" | "di" => ColorSpaceRef::DavinciIntermediate,
        "pixllog" | "pixl-log" => ColorSpaceRef::PixlLog,
        _ => return None,
    })
}

/// `--sdr <space>`: render the HDR master (with `--hdr-white` on a PQ/HLG
/// source, or `--expand`) for an SDR display, with `--sdr-op` (bt2390),
/// `--sdr-source-peak` (the master's peak), `--sdr-target-peak` (203) and
/// `--sdr-gamut` (compress) — this CLI's choices, the engine has none.
fn sdr_from_flags(args: &[String]) -> Option<SdrRendition> {
    let to = flag(args, "--sdr").and_then(space)?;
    let master_peak = flag(args, "--hdr-peak")
        .or_else(|| flag(args, "--peak"))
        .and_then(|v| v.parse().ok())
        .unwrap_or(1000.0);
    Some(SdrRendition {
        to,
        operator: match flag(args, "--sdr-op").unwrap_or("bt2390") {
            "hable" => ToneMapOperator::Hable,
            "reinhard" => ToneMapOperator::Reinhard,
            "clip" => ToneMapOperator::Clip,
            _ => ToneMapOperator::Bt2390,
        },
        mode: tone_map_mode(args, "--sdr-mode"),
        source_peak_nits: num(args, "--sdr-source-peak", master_peak),
        target_peak_nits: num(args, "--sdr-target-peak", 203.0),
        gamut: if flag(args, "--sdr-gamut") == Some("clip") {
            GamutMap::Clip
        } else {
            GamutMap::Compress
        },
        intent: RenderingIntent::RelativeColorimetric,
        black_point_compensation: true,
        grade: None,
    })
}

/// `--gain-map base | apply:<stops>:<pq|hlg>`.
fn gain_map_from_flags(args: &[String]) -> Result<Option<GainMapMode>, PixlError> {
    let Some(text) = flag(args, "--gain-map") else {
        return Ok(None);
    };
    let parts: Vec<&str> = text.split(':').collect();
    match parts.as_slice() {
        ["base"] => Ok(Some(GainMapMode::Base)),
        ["apply", stops, signal] => Ok(Some(GainMapMode::Apply {
            headroom_stops: stops
                .parse()
                .map_err(|_| bad_flag(&format!("--gain-map: `{stops}` is not a number")))?,
            signal: space(signal)
                .ok_or_else(|| bad_flag(&format!("--gain-map: `{signal}` is not pq or hlg")))?,
        })),
        _ => Err(bad_flag(&format!(
            "--gain-map: expected base or apply:<stops>:<pq|hlg>, got `{text}`"
        ))),
    }
}

/// `--gain-map-out <scale>,<channels>,<quality>,<min>,<max>,<cap min>,<cap
/// max>`, with gamma 1 and Adobe's 1/64 offsets — this CLI's choices.
fn gain_map_out_from_flags(args: &[String]) -> Result<Option<GainMapEncode>, PixlError> {
    Ok(
        numbers::<f32>(args, "--gain-map-out", 7)?.map(|v| GainMapEncode {
            scale: v[0] as u8,
            channels: v[1] as u8,
            quality: v[2] as u8,
            gamma: 1.0,
            offset_sdr: 1.0 / 64.0,
            offset_hdr: 1.0 / 64.0,
            gain_min_log2: v[3],
            gain_max_log2: v[4],
            hdr_capacity_min: v[5],
            hdr_capacity_max: v[6],
        }),
    )
}

/// A number flag, or `fallback` when the flag is absent. A flag given but
/// unreadable stops the CLI: it never guesses a value for one.
fn num<T: std::str::FromStr>(args: &[String], name: &str, fallback: T) -> T {
    match flag(args, name) {
        None => fallback,
        Some(v) => v.parse().unwrap_or_else(|_| {
            eprintln!("pixl: {name}: cannot read `{v}` as a number");
            std::process::exit(2)
        }),
    }
}

/// A number flag that must read when given: `None` when absent.
fn stated<T: std::str::FromStr>(args: &[String], name: &str) -> Result<Option<T>, PixlError> {
    flag(args, name)
        .map(|v| {
            v.parse()
                .map_err(|_| bad_flag(&format!("{name}: cannot read `{v}` as a number")))
        })
        .transpose()
}

/// `--threads`, or every core the machine offers: the engine never picks a
/// thread count, so this CLI does.
fn threads(args: &[String]) -> u32 {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get() as u32);
    num(args, "--threads", cores)
}

fn run_convert(args: &[String]) -> Result<(), PixlError> {
    let source = args
        .first()
        .ok_or_else(|| PixlError::invalid_public("source", "convert needs an input path"))?;
    let sink = args
        .get(1)
        .ok_or_else(|| PixlError::invalid_public("sink", "convert needs an output path"))?;

    let input = input_from_flags(args)?;

    let quality: u8 = num(args, "--quality", 85);
    let effort: u8 = num(args, "--effort", 7);
    let threads: u32 = threads(args);
    let distance: f32 = num(args, "--distance", 1.0);
    let lossless = present(args, "--lossless");
    let bit_depth: u8 = num(args, "--bit-depth", 8);
    let chroma = match flag(args, "--chroma").unwrap_or("420") {
        "444" => Chroma::Yuv444,
        "422" => Chroma::Yuv422,
        _ => Chroma::Yuv420,
    };

    let gain_map_out = gain_map_out_from_flags(args)?;
    let encode = match flag(args, "--encode").unwrap_or("jxl-lossless") {
        "jxl-lossy" => Encode::JxlLossy {
            distance,
            effort,
            threads,
        },
        "jxl-lossless" => Encode::JxlLossless { effort, threads },
        // The master after the optics, for later renders (`--color master`
        // and the fields before the seam only; render with `--input
        // master-cache`).
        "master-cache" => Encode::MasterCache { effort, threads },
        "jxl-repack" => Encode::JxlJpegRepack { effort, threads },
        "jpeg-from-jxl" => Encode::JpegFromJxl,
        "jpeg" => Encode::Jpeg {
            quality,
            subsampling: match flag(args, "--subsampling").unwrap_or("420") {
                "444" => Subsampling::Yuv444,
                "422" => Subsampling::Yuv422,
                "420" => Subsampling::Yuv420,
                other => {
                    return Err(bad_flag(&format!(
                        "--subsampling: 444, 422 or 420, not `{other}`"
                    )));
                }
            },
            optimize: true,
            gain_map: gain_map_out,
        },
        // `--png-compression fast` is for a PNG nobody keeps (a decode to
        // score): the same pixels, written several times sooner.
        "png" => match flag(args, "--png-compression").unwrap_or("balanced") {
            "fast" => Encode::Png {
                compression: PngCompression::Fast,
                filter: PngFilter::NoFilter,
            },
            "best" => Encode::Png {
                compression: PngCompression::Best,
                filter: PngFilter::Adaptive,
            },
            _ => Encode::Png {
                compression: PngCompression::Balanced,
                filter: PngFilter::Adaptive,
            },
        },
        "avif" => Encode::Avif {
            quality,
            lossless,
            bit_depth,
            chroma,
            speed: num(args, "--speed", 6),
            matrix: matrix(args),
            gain_map: gain_map_out,
            // The encoder's own threads: `--avif-threads`, else `--threads`.
            threads: num(args, "--avif-threads", threads).min(64),
            // libheif's choice when nothing is said; the engine has none.
            tune: match flag(args, "--avif-tune").unwrap_or("ssim") {
                "psnr" => AvifTune::Psnr,
                "iq" => AvifTune::Iq,
                _ => AvifTune::Ssim,
            },
            // One coded image unless `--avif-tile <pixels>` names a grid.
            tiling: match flag(args, "--avif-tile").and_then(|v| v.parse().ok()) {
                Some(tile) => AvifTiling::Grid { tile },
                None => AvifTiling::Single,
            },
        },
        "tiff" => Encode::Tiff {
            compression: TiffCompression::Deflate,
        },
        "pixels" => Encode::Pixels {
            sample: match flag(args, "--sample").unwrap_or("u8") {
                "u16" => PixelSample::U16,
                "f16" => PixelSample::F16,
                "f32" => PixelSample::F32,
                _ => PixelSample::U8,
            },
        },
        "webp" => Encode::WebP {
            quality,
            lossless,
            method: num(args, "--method", 4),
        },
        "dng" => Encode::Dng {
            compression: if present(args, "--uncompressed") {
                DngCompression::Uncompressed
            } else if present(args, "--jxl-tiles") {
                DngCompression::JxlLossless {
                    effort,
                    interleave: num(args, "--interleave", 1),
                }
            } else {
                DngCompression::Lossless
            },
            embed_original: present(args, "--embed-original"),
            preview: true,
            thumbnail: true,
            crop: DngCrop::Best,
            apply_scaling: false,
            predictor: num(args, "--predictor", 1),
            index: 0,
        },
        "linear-dng" => Encode::LinearDng {
            compression: if present(args, "--uncompressed") {
                LinearDngCompression::Uncompressed
            } else if present(args, "--deflate") {
                LinearDngCompression::Deflate
            } else {
                LinearDngCompression::Lossless {
                    predictor: num(args, "--predictor", 1),
                }
            },
        },
        other => {
            return Err(PixlError::invalid_public(
                "--encode",
                format!("unknown encoder {other}"),
            ));
        }
    };

    let is_dng = matches!(encode, Encode::Dng { .. });

    let resize = if let Some(f) = flag(args, "--scale") {
        Resize::Scale {
            factor: f.parse().unwrap_or(1.0),
        }
    } else if let Some(i) = args.iter().position(|a| a == "--exact") {
        Resize::Exact {
            width: args.get(i + 1).and_then(|v| v.parse().ok()).unwrap_or(0),
            height: args.get(i + 2).and_then(|v| v.parse().ok()).unwrap_or(0),
        }
    } else {
        Resize::None
    };

    let resampler = kernel(flag(args, "--resampler").unwrap_or("lanczos3"));

    // Everything about the model is stated here, by the caller.
    let upscaler = if resampler == Resampler::Ai {
        let provider = provider_from_flags(args);
        // The tensor convention: Real-ESRGAN's unless the flags say otherwise.
        let tensor = |name: &str| {
            let mut t = TensorSpec::nchw_rgb_unit(name);
            if flag(args, "--ai-layout") == Some("nhwc") {
                t.layout = TensorLayout::Nhwc;
            }
            if flag(args, "--ai-order") == Some("bgr") {
                t.order = ChannelOrder::Bgr;
            }
            if args.iter().any(|a| a == "--ai-f16") {
                t.element = TensorElement::F16;
            }
            t
        };
        let overlap = num(args, "--ai-overlap", 16);
        let tiling = match flag(args, "--ai-fixed").and_then(|s| s.split_once('x')) {
            Some((w, h)) => ModelInput::Fixed {
                width: w.parse().unwrap_or(0),
                height: h.parse().unwrap_or(0),
                overlap,
            },
            None => ModelInput::Dynamic {
                tile: num(args, "--ai-tile", 512),
                overlap,
                multiple: num(args, "--ai-multiple", 2),
            },
        };
        Some(UpscalerRef {
            model: ModelRef::Onnx(OnnxModel {
                model_path: flag(args, "--ai-model").unwrap_or("").to_string(),
                runtime_library: flag(args, "--ai-runtime").unwrap_or("").to_string(),
                provider,
                session: SessionSpec {
                    threads: num(args, "--ai-threads", 4),
                    optimisation: GraphOptimisation::All,
                    deterministic: true,
                    intra_op_spinning: flag(args, "--ai-spin") == Some("on"),
                    cpu_arena: flag(args, "--ai-arena") != Some("off"),
                    dimensions: Vec::new(),
                },
            }),
            model_space: ModelSpace::Srgb,
            input: tensor(flag(args, "--ai-in").unwrap_or("input")),
            output: tensor(flag(args, "--ai-out").unwrap_or("output")),
            scale: num(args, "--ai-scale", 2),
            tiling,
            then: flag(args, "--ai-then").map(kernel),
            alpha: match flag(args, "--ai-alpha").unwrap_or("lanczos3") {
                "model" => AlphaUpscale::Model,
                k => AlphaUpscale::Resample(kernel(k)),
            },
        })
    } else {
        None
    };

    let pixel = PixelSpec {
        depth: flag(args, "--depth").and_then(|d| match d {
            "8" => Some(Depth::Eight),
            "16" => Some(Depth::Sixteen),
            "32" | "f32" => Some(Depth::F32),
            _ => None,
        }),
        channels: flag(args, "--channels").and_then(|c| c.parse().ok()),
    };

    let intent = match flag(args, "--intent").unwrap_or("relative") {
        "perceptual" => RenderingIntent::Perceptual,
        "saturation" => RenderingIntent::Saturation,
        "absolute" => RenderingIntent::AbsoluteColorimetric,
        _ => RenderingIntent::RelativeColorimetric,
    };

    let color = if let Some(h) = flag(args, "--master") {
        // The engine's own numbers: the CLI states only the flag, the
        // ceiling and, when given, the peak.
        let peak = match stated(args, "--master-peak")? {
            Some(n) => MasterPeak::Nits(n),
            None => MasterPeak::Measured,
        };
        let look = match flag(args, "--look") {
            None | Some("colorimetric") => RawLook::Colorimetric,
            Some(l) => match l.strip_prefix("pixl:").and_then(|v| v.parse().ok()) {
                Some(version) => RawLook::Pixl { version },
                None => {
                    return Err(bad_flag(&format!(
                        "--look: colorimetric or pixl:<version>, not `{l}`"
                    )));
                }
            },
        };
        let reach = match stated(args, "--master-reach")? {
            Some(r) => MasterReach::Stated(r),
            None => MasterReach::Measured,
        };
        let float = match flag(args, "--master-float") {
            None | Some("pixlrgb") => MasterFloat::LinearPixlRgb,
            Some("p3") => MasterFloat::ExtendedLinearDisplayP3,
            Some(f) => {
                return Err(bad_flag(&format!(
                    "--master-float: pixlrgb or p3, not `{f}`"
                )));
            }
        };
        let bad = || {
            bad_flag(&format!(
                "--master: off, on:peak, on:<nits> or on:display:<white>,<peak>, not `{h}`"
            ))
        };
        let ceiling = match h {
            "off" => None,
            "on:peak" => Some(Ceiling::Peak),
            on => match on.strip_prefix("on:") {
                Some(d) if d.starts_with("display:") => {
                    let (w, p) = d["display:".len()..].split_once(',').ok_or_else(bad)?;
                    Some(Ceiling::Display {
                        white_nits: w.parse().map_err(|_| bad())?,
                        peak_nits: p.parse().map_err(|_| bad())?,
                    })
                }
                Some(n) => Some(Ceiling::Nits(n.parse().map_err(|_| bad())?)),
                None => return Err(bad()),
            },
        };
        ColorPolicy::Master {
            headroom: ceiling.is_some(),
            peak,
            ceiling,
            reach,
            look,
            float,
            companion: stated(args, "--master-companion")?.map(|longest_side| SdrCompanion {
                longest_side,
                resampler: kernel(flag(args, "--resampler").unwrap_or("lanczos3")),
            }),
        }
    } else if let Some(op) = flag(args, "--expand") {
        ColorPolicy::Expand {
            to: flag(args, "--color")
                .and_then(space)
                .unwrap_or(ColorSpaceRef::Rec2100Pq),
            operator: match op {
                "bt2446a" | "bt2446" => ExpandOperator::Bt2446A,
                _ => ExpandOperator::Linear {
                    sdr_white_nits: num(args, "--sdr-white", 203.0),
                },
            },
            peak_nits: num(args, "--peak", 1000.0),
            limit: limit_from_flags(args),
        }
    } else if let Some(op) = flag(args, "--tonemap") {
        // Every judgement in an HDR → SDR conversion is stated on the command
        // line; the engine takes them as given.
        ColorPolicy::ToneMap {
            to: flag(args, "--color")
                .and_then(space)
                .unwrap_or(ColorSpaceRef::Srgb),
            operator: match op {
                "bt2390" => ToneMapOperator::Bt2390,
                "hable" => ToneMapOperator::Hable,
                "reinhard" => ToneMapOperator::Reinhard,
                _ => ToneMapOperator::Clip,
            },
            mode: tone_map_mode(args, "--tonemap-mode"),
            source_peak: match flag(args, "--source-peak").unwrap_or("file") {
                "file" => Peak::FromFile,
                n => Peak::Nits(n.parse().unwrap_or(1000.0)),
            },
            target_peak_nits: num(args, "--target-peak", 203.0),
            gamut: if flag(args, "--gamut") == Some("clip") {
                GamutMap::Clip
            } else {
                GamutMap::Compress
            },
            intent,
            black_point_compensation: !present(args, "--no-bpc"),
        }
    } else if let Some(to) = flag(args, "--color").and_then(space) {
        ColorPolicy::ConvertTo {
            to,
            intent,
            black_point_compensation: !present(args, "--no-bpc"),
            gamut: if flag(args, "--gamut") == Some("compress") {
                ConvertGamut::Compress {
                    reach: match stated(args, "--master-reach")? {
                        Some(r) => MasterReach::Stated(r),
                        None => MasterReach::Measured,
                    },
                }
            } else {
                ConvertGamut::Clip
            },
        }
    } else if let Some(to) = flag(args, "--assign").and_then(space) {
        ColorPolicy::Assign { to }
    } else {
        ColorPolicy::Preserve
    };

    let raw = raw_mode(args)?;
    let raw_for_lens = raw.clone();

    // Raw samples have no container to write: the engine returns them, and
    // the CLI writes them out with the layout printed beside them.
    let raw_samples = matches!(encode, Encode::Pixels { .. });
    let request = ConvertRequest {
        source: Source::Path(source.clone()),
        sink: if raw_samples {
            Sink::Bytes
        } else {
            Sink::Path(sink.clone())
        },
        input,
        resize,
        resampler,
        pixel,
        encode,
        // A DNG always carries the camera's EXIF and never an ICC or XMP, so the
        // engine accepts only that exact policy. Deciding it here is the caller's
        // job — which is precisely why the engine refuses to assume it.
        metadata: if is_dng {
            MetadataPolicy::dng()
        } else if present(args, "--strip")
            || present(args, "--headroom")
            || present(args, "--inspect-mask")
        {
            MetadataPolicy::strip_all()
        } else {
            MetadataPolicy::preserve_all()
        },
        color,
        raw,
        upscaler,
        grade: grade_from_flags(args)?,
        dither: match flag(args, "--dither").and_then(|s| s.parse::<u64>().ok()) {
            Some(seed) => Dither::TriangularNoise { seed },
            None => Dither::None,
        },
        hdr: hdr_from_flags(args),
        threads,
        limits: limits_from_flags(args)?,
        framing: framing_from_flags(args, resampler)?,
        region: region_from_flags(args)?,
        // The flags build one layer, so its mask is layer 0's.
        inspect: if present(args, "--inspect-mask") {
            Some(Inspect::LayerMask { layer: 0 })
        } else {
            flag(args, "--headroom")
                .and_then(|s| s.parse().ok())
                .map(|stops| Inspect::Headroom { stops })
        },
        overlays: overlay_from_flags(args)?,
        enhance: enhance_from_flags(args)?,
        lens: match (present(args, "--lens-dng"), &raw_for_lens) {
            // `--lens-dng`: the DNG's OpcodeList3 for this develop, the
            // pixels outside as `--lens-outside` says, `--resampler`'s kernel.
            (true, Some(mode)) => {
                dng_lens_correction(probe(Source::Path(source.clone()))?, mode.clone())?
                    .lens
                    .map(|mut lens| -> Result<LensCorrection, PixlError> {
                        if lens.distortion.is_some() {
                            lens.outside = Some(outside_from_flag(
                                flag(args, "--lens-outside"),
                                "--lens-outside",
                            )?);
                            lens.resampler =
                                Some(kernel(flag(args, "--resampler").unwrap_or("lanczos3")));
                        }
                        Ok(lens)
                    })
                    .transpose()?
            }
            (true, None) => return Err(bad_flag("--lens-dng: needs --raw develop|scene")),
            (false, _) => lens_from_flags(args)?,
        },
        retouch: retouch_from_flags(args)?,
        output_sharpen: output_sharpen_from_flags(args)?,
        measure: measure_from_flags(args)?,
        sdr: sdr_from_flags(args),
        gain_map: gain_map_from_flags(args)?,
        cancel: None,
        sessions: Vec::new(),
        decode_reduce: None,
    };
    let byte_exact = matches!(
        &request.encode,
        Encode::Dng { .. } | Encode::JxlJpegRepack { .. } | Encode::JpegFromJxl
    );
    if byte_exact {
        let report = transcode(request)?;
        let ratio = if report.input_bytes > 0 {
            report.output_bytes as f64 / report.input_bytes as f64 * 100.0
        } else {
            0.0
        };
        println!(
            "{} -> {}  {} B -> {} B ({ratio:.1}%)",
            source, sink, report.input_bytes, report.output_bytes
        );
        println!(
            "  {}x{} {} channels {:?}",
            report.width, report.height, report.channels, report.depth
        );
        println!(
            "  colour: {} (source {:?})  icc={} cicp={}",
            report.color.space,
            report.color.source,
            report.color.icc_written,
            report.color.cicp_written
        );
        let l = &report.loss;
        println!(
            "  loss: {}→{} bits, {} rounding(s)",
            l.source_bits, l.output_bits, l.quantisations
        );
        println!(
            "  metadata: exif={} icc={} xmp={} iptc={}",
            report.metadata_written.exif,
            report.metadata_written.icc,
            report.metadata_written.xmp,
            report.metadata_written.iptc
        );
        if let Some(d) = &report.dng {
            println!(
                "  dng: {}×{}×{} {}, preview {}, thumbnail {}, original {}, maker note {}, opcode lists {}",
                d.width,
                d.height,
                d.samples_per_pixel,
                d.compression,
                d.preview,
                d.thumbnail,
                d.original_embedded,
                d.maker_note,
                d.opcode_lists
            );
            for note in &d.notes {
                println!("       note: {note}");
            }
        }
        println!("  timing: encode {}ms", report.encode_ms);
        return Ok(());
    }

    let report = convert(request)?;
    if raw_samples && let Written::Bytes(bytes) = &report.written {
        write_file(sink, bytes)?;
    }
    let out_bytes = match &report.written {
        Written::File { bytes, .. } => *bytes,
        Written::Bytes(bytes) => bytes.len() as u64,
    };
    let info = probe(Source::Path(source.clone()))?;
    let ratio = if info.bytes > 0 {
        out_bytes as f64 / info.bytes as f64 * 100.0
    } else {
        0.0
    };
    println!(
        "{} -> {}  {} B -> {} B ({ratio:.1}%)",
        source, sink, info.bytes, out_bytes
    );
    println!(
        "  source: {} {}x{} {} channels {:?}, {} significant bits, colour {} ({:?})",
        info.format,
        info.width,
        info.height,
        info.channels,
        info.depth,
        info.bits,
        info.color,
        info.color_source
    );
    if raw_samples
        && let Some(node) = report.render.nodes.iter().find(|n| n.kind == "EncodeFile")
        && let Some(detail) = &node.detail
    {
        println!("  pixels: {detail}");
    }
    for (name, value) in &report.render.outputs {
        match (name.as_str(), value) {
            ("file", _) => {}
            ("measure", Value::Measurement(m)) => {
                if let Some(stats) = m.downcast_ref::<ImageStats>() {
                    println!("  measured in {} ms:", stats.analyze_ms);
                    print_stats(stats, "    ");
                }
            }
            _ => println!("  output {name}: {:?} {:?}", value.ty(), value.rect()),
        }
    }
    for node in &report.render.nodes {
        let rect = match node.rect {
            Some(r) => format!("{}x{} at {},{}", r.width, r.height, r.x, r.y),
            None => "-".into(),
        };
        println!(
            "  node {:<22} {} {:>20} {:>8} µs{}{}{}",
            node.kind,
            node.uid,
            rect,
            node.micros,
            if node.cache_hit { " cached" } else { "" },
            if node.exact { "" } else { " inexact" },
            node.detail
                .as_ref()
                .map_or(String::new(), |d| format!("  {d}")),
        );
    }
    if !report.render.checks.is_empty() {
        let check_us: u64 = report.render.checks.iter().map(|c| c.check_us).sum();
        println!("  checks: {} ({} µs)", report.render.checks.len(), check_us);
    }
    Ok(())
}

/// A master cache's record: what made it, from what, and what a render from
/// it is held to.
fn print_master_cache(label: &str, c: &MasterCacheInfo) {
    println!(
        "{label} PIXL {}, a {} × {} × {} frame from {} bytes of {:?} (SHA-256 {}); held to {}",
        c.engine_version,
        c.width,
        c.height,
        c.channels,
        c.source_bytes,
        c.input,
        c.source_sha256,
        c.fields.join(", ")
    );
}
