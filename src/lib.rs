//! # PIXL
//!
//! A media engine that makes no decisions: photo, video, sound, vector, type,
//! design, 3D and effects, as one typed [`graph`].
//!
//! The caller states everything: formats, geometry, kernels, codecs, every
//! encoder parameter, colour, threads and metadata. PIXL executes exactly that and
//! reports what it did, or returns an error naming the field to change. There is
//! no routing heuristic, no device probing, no platform clamping, no silent
//! fallback and no background work — batching, concurrency, progress and the
//! decision to cancel belong to whoever calls this. A [`CancelToken`] on the
//! request is only a flag PIXL looks at.
//!
//! Colour is the one place PIXL is opinionated about *honesty* rather than
//! policy: it will not emit a file whose colour description disagrees with its
//! pixels. If a request would require that, it fails instead.
//!
//! ```no_run
//! use pixl_engine::*;
//!
//! let report = convert(ConvertRequest {
//!     source: Source::Path("photo.jpg".into()),
//!     sink: Sink::Path("photo.jxl".into()),
//!     input: InputFormat::Jpeg,
//!     resize: Resize::None,
//!     resampler: Resampler::Lanczos3,
//!     pixel: PixelSpec::keep(),
//!     encode: Encode::JxlLossless { effort: 7, threads: 4 },
//!     metadata: MetadataPolicy::preserve_all(),
//!     colour: ColourPolicy::Preserve,
//!     raw: None,
//!     upscaler: None,
//!     grade: None,
//!     dither: Dither::None,
//!     hdr: None,
//!     sdr: None,
//!     gain_map: None,
//!     threads: 4,
//!     framing: None,
//!     region: None,
//!     inspect: None,
//!     overlays: None,
//!     enhance: None,
//!     lens: None,
//!     retouch: None,
//!     output_sharpen: None,
//!     measure: None,
//!     cancel: None,
//!     limits: None,
//!     sessions: Vec::new(),
//!     decode_reduce: None,
//! })?;
//! println!("{:?} in {} nodes", report.written, report.render.nodes.len());
//! # Ok::<(), PixlError>(())
//! ```

// A type reachable from the public surface must be nameable from it.
#![warn(unnameable_types)]
// What only the AVIF encoder and libheif's decoder call.
#![cfg_attr(not(feature = "libheif"), allow(dead_code))]
use std::time::Instant;

use crate::color::apply::Pixels;
use crate::gainmap::GainMapRead;

pub(crate) mod ai;
pub(crate) mod analysis_frame;
pub(crate) mod analyze;
pub(crate) mod atomic_write;
pub(crate) mod bytes;
pub(crate) mod cancel;
pub(crate) mod clipfx;
pub(crate) mod color;
pub(crate) mod comp;
pub(crate) mod decode;
pub(crate) mod demosaic;
pub(crate) mod design;
pub(crate) mod dng;
pub(crate) mod document;
pub(crate) mod encode;
pub(crate) mod enhance;
pub(crate) mod error;
pub(crate) mod exif;
pub(crate) mod expand;
pub mod expr;
pub mod frame;
pub(crate) mod framing;
pub(crate) mod gainmap;
pub mod graph;
// Held measurements (Pass 116e): what a render measured, for a later one.
pub(crate) mod held;
// The GPU grade path (Pass 116): its surface in every build, the device
// behind `gpu`.
pub(crate) mod gpu;
pub(crate) mod image;
// The calls into libjpeg-turbo, or without `jpeg` their refusals.
#[cfg_attr(not(feature = "jpeg"), path = "jpeg_sys_absent.rs")]
pub(crate) mod jpeg_sys;
pub(crate) mod jxl_sys;
pub(crate) mod lateral_ca;
pub(crate) mod layout;
pub(crate) mod lens;
pub(crate) mod libraw_sys;
pub(crate) mod limits;
pub(crate) mod lines;
pub(crate) mod lottie;
pub mod maker;
pub(crate) mod mask_measure;
pub(crate) mod master_cache;
pub(crate) mod metadata;
pub(crate) mod multi;
pub(crate) mod par;
pub mod pcm;
pub(crate) mod print;
pub(crate) mod raw;

// pixl_libraw (LibRaw and PIXL's shim, a shared library) comes from
// `libraw-src`; naming the crate is what makes rustc link it (its Rust side
// is empty).
#[cfg(feature = "raw")]
use libraw_src as _;
pub(crate) mod pdf;
#[cfg(fuzzing)]
pub use pdf::fuzz as pdf_fuzz;
pub(crate) mod raw_noise;
pub(crate) mod raw_scene;
pub(crate) mod request;
pub(crate) mod resize;
pub(crate) mod retouch;
pub(crate) mod sanity;
#[cfg(feature = "schema")]
pub mod schema;
pub(crate) mod source_info;
pub(crate) mod suggest;
pub(crate) mod text;
pub(crate) mod time;
pub(crate) mod upright;
pub(crate) mod vector_ops;
pub(crate) mod vector_tiles;
pub(crate) mod video;
pub(crate) mod warp;

pub use ai::benchmark::{
    BenchmarkCase, BenchmarkFeed, BenchmarkReport, BenchmarkRequest, Budgets, CaseReport,
    FeedInput, benchmark,
};
pub use ai::concept::{ConceptSegmentReport, ConceptSegmentRequest, segment_concept};
pub use ai::embedding::PromptEmbedding;
pub use ai::prompt::segment_prompt;
pub use ai::session::ModelSession;
pub use cancel::{CancelToken, Progress};
pub use color::white_balance::white_balance_from_pixel;
pub use design::{
    aspect_margins, detach_instance, instantiate_component, network_edits, network_to_nodes,
    push_overrides_to_main, reset_overrides, token_edits, token_usage,
};
pub use dng::lens::{DngLensSuggestion, dng_lens_correction};
pub use error::PixlError;
pub use expand::expand_canvas_edits;
pub use framing::framing_crop;
pub use gpu::host::VulkanDevice;
pub use gpu::parity::{OutputParity, ParityReport, parity};
#[cfg(all(feature = "gpu", target_os = "linux"))]
pub use gpu::texture::DmaBuf;
pub use gpu::texture::{GpuTexel, GpuTexture, GpuTextureSpec, TextureSignal};
#[cfg(feature = "gpu")]
pub use gpu::view::{GpuView, Shown};
pub use gpu::{GpuAdapter, GpuBackend, GpuSession, GpuSpec};
pub use gpu::{GpuFrame, GpuFrameSpec, GpuSample};
pub use graph::lower::convert::{ConvertGraphReport, Written};
pub use layout::{layout, layout_edits};
pub use lens::{LensReport, lens_frame};
pub use lottie::{LottieExportReport, LottieExportRequest, export_lottie};
pub use par::{Pool, Threads};
pub use raw::dcp::{DcpProfile, read_camera_profile};
pub use request::LightLevel;
pub use request::{ConvertRequest, SourceInfo, TranscodeReport};
pub use suggest::suggest_encode;
pub use svg_import::import_svg;
pub use upright::upright_from_lines;

// Every type a public signature or payload reaches, nameable from the root
// (`unnameable_types` above keeps this list complete).
pub use ai::concept::{
    BoxLayout, ConceptDecoder, ConceptExemplar, ConceptInstance, ConceptPrompt, ConceptTextEncoder,
    ExemplarInputs,
};
pub use ai::embedding::{EmbeddedTensor, EmbeddingProvenance, PromptEmbeddingReport};
pub use ai::faces::{
    Blendshape, Face, FaceCrop, FaceDecoder, FaceDetector, FaceLandmarker, FaceOutlines,
    FaceReport, FacesFrame, LandmarkDecoder,
};
pub use ai::inpaint::{InpainterRef, MaskTensor};
pub use ai::port::{ElementType, ModelDescription, ModelRuntime, Tensor, TensorData, TensorInfo};
pub use ai::prompt::{
    Candidates, FedPoint, PointLabel, Prompt, PromptDecoder, PromptEncoder, PromptPlane,
    PromptPoint, PromptSegmentReport, PromptSegmentRequest,
};
pub use ai::segment::{
    Activation, ClassSegmenter, GridRect, InputScale, LetterboxAnchor, PlaneName, PlanePng,
    PlaneQuantity, PlaneSource, PlaneUpsample, SegmentFit, SegmentFrame, SegmentPlane,
    SegmentReport, SegmentSize, Segmenter,
};
pub use ai::{
    ChannelOrder, ConditionValue, Conditioning, DimensionOverride, EnhancerRef, GraphOptimisation,
    ModelEncoding, ModelIdentity, ModelInput, ModelRan, ModelRef, ModelSpace, OnnxModel,
    SessionSpec, TensorElement, TensorLayout, TensorSpec,
};
pub use analyze::cull::{
    FocusReport, LookAlikeReport, MotionBlurReport, MotionEstimate, MotionLength,
};
pub use analyze::scopes::{
    ChromaticityReport, ChromaticitySpec, ScopeReport, ScopeSpec, VectorscopeReport,
    VectorscopeSpec, WaveformPlanes, WaveformReport, WaveformSpec,
};
pub use analyze::{
    AnalysisDomain, Histogram, HueBin, ImageStats, Measure, MeasureAt, NoiseEstimate, Percentile,
    TransparentPixels,
};
pub use anim::{BezierCurve, BezierKey};
pub use cancel::Cancel;
pub use color::camera_log::{CameraLog, LogC3Ei};
pub use color::grade::{
    AddColour, AdjustmentSmoothing, BandAdjust, Blend, BlendMode, Bloom, BloomSource, Cdl,
    ChannelMixer, ChromaGrain, ClampedSamples, ColourFamily, ColourGrade, Curve, CurvePoint,
    CurveReach, CurveSplits, Curves, Defringe, Dehaze, Denoise, Density, DensityBands, Fill,
    FringeBand, GainBalance, GaussianBlur, Grade, GradeLayer, GradeLayerReport, GradeOp,
    GradeReport, GradeSpace, GradeStage, GradeStageReport, GradientMap, GradientStop, Grain,
    GrainResponse, GuidedBase, Halation, HighPass, HslBands, HslKey, KeyBand, Levels,
    LocalContrast, LocalLaplacianBase, LogWheels, LumaPrimary, LutRef, MotionBlur, OutOfDomain,
    OutputSharpen, ParametricCurve, Posterize, Primary, Rgb, SelectiveAdjustment, SelectiveColour,
    Sharpen, Threshold, Tone, ToneBase, Vibrance, Vignette, VignetteStyle, Wheel, WhiteBalance,
};
pub use color::mask::{
    BidirectionalGradient, BilateralSolver, BrushStroke, BrushStrokes, Contour, Dab, DepthQuantity,
    DepthRange, DepthSource, EdgeKey, EdgeSnap, Feather, FeatherEdge, FillRule, GuidedRefine,
    LinearGradient, Mask, MaskBounds, MaskComponent, MaskEdge, MaskMode, MaskReport, MaskShape,
    Matting, Point, Polygon, RadialGradient, Radii, Ramp, RasterMask, RasterRef, Refine,
    RefineGuide, WandKey,
};
pub use color::master::{Ceiling, MasterFloat, MasterPeak, MasterReach, SdrCompanion};
pub use color::overlay::{Overlay, OverlayRect};
pub use color::{
    Cicp, ColourPolicy, ColourSource, ColourSpaceRef, ConvertGamut, ExpandOperator, GamutMap,
    HdrLimit, HdrWorking, Peak, RenderingIntent, SignalTransfer, ToneMapMode, ToneMapOperator,
};
pub use comp::{
    AnimLayer, Camera, CameraAnimation, CameraCut, Comp, CompKind, CompLayer, CompLibrary,
    LayerOrdering, LayerSpace, MatteMode, MatteRef, Outline, ParamBinding, ParamTarget, Shutter,
};
pub use design::{
    CanvasAlign, DanglingOverride, GraphBinding, HandleCoupling, ModeDef, NetCurve, NetSegment,
    NetworkChange, OverrideReport, PointRemoval, ResetScope, ScopeRule, SegmentEnd, TokenKind,
    TokenSet, TokenUsage, TokenUse, TokenValue, Variable, VectorNetwork,
};
pub use document::{
    BitmapTip, Document, DocumentLayer, DocumentLayerKind, GradientStopPaint, GroupIsolation, Knot,
    LayerStyle, LayerTransform, LineCap, LineJoin, LiquifyDab, LiquifyStroke, LiveShape,
    PaintDynamics, PaintTip, PathOp, Pen, PenResponse, PenState, StrokeAlign, Subpath, TextAlign,
    TextFont, TextFrame, TipGrain, TipInk, TipTurn, VectorPaint, VectorPath, VectorStroke,
    WarpGrid,
};
pub use expand::Margins;
pub use framing::{CropRect, Framing, Orientation, Outside, Region, Transform};
pub use gainmap::{GainMapEncode, GainMapInfo, GainMapKind, GainMapMode};
pub use gpu::GpuBuffer;
pub use gpu::exec::{GpuPixels, Transfer, TransferDirection};
pub use gpu::spec::{ParityClass, Tolerance};
pub use image::Image;
pub use lateral_ca::{LateralCaFit, LateralCaReport};
pub use layout::{
    AutoLayoutSpec, Axis, Constraint, ConstraintH, ConstraintV, CrossAlign, FrameClip, FrameNode,
    GridSpec, GridTrack, LayoutKey, LayoutNode, LayoutReport, LayoutRun, LayoutScene, LayoutSpec,
    LeafNode, Placement, SizeMode, SizeSpec,
};
pub use lens::{
    ChannelPlanes, Distortion, DistortionModel, Fisheye, FisheyePolynomial, FisheyeProjection,
    FlatField, LateralCa, LateralCaModel, LensCorrection, LensGeometry, RadiusUnit, TcaPoly3,
    Vignetting, VignettingApply, VignettingAt, WarpFisheye, WarpRectilinear,
};
pub use limits::Limits;
pub use lottie::LottieStats;
pub use mask_measure::{
    DepthAgreement, DepthCheck, DepthSpread, MaskComparison, MaskMeasureReport, MaskMeasureRequest,
    MaskPlane, MaskShapeStats, NormalisedBounds, PlaneInput,
};
pub use master_cache::MasterCacheInfo;
pub use metadata::{CameraPlanes, Meta};
pub use multi::{AlignReport, FrameShare, FrameUseReport};
/// The audio runtime and FLAC, whose types `graph::audio` speaks.
pub use pixl_audio;
pub use print::{Ink, PlateStats, PreflightReport, PreflightVerdict};
pub use raw::dcp::{HueSatTable, TableEncoding};
pub use raw::demosaic_model::{
    DemosaicModel, DemosaicNoise, MosaicEncoding, RawCfa, SceneDemosaic,
};
pub use raw::look::RawLook;
pub use raw::mosaic_denoise::{
    KSigmaAnchor, MosaicDenoise, MosaicNoise, MosaicPlaneNoise, NoiseFit, RawDenoiserRef,
};
pub use raw_noise::{RawNoiseReport, RawNoiseRequest, RawPlaneReading};
pub use request::{
    AVIF_GRID_MAX_COUNT, AVIF_SINGLE_MAX_PIXELS, AVIF_SINGLE_MAX_SIDE, AVIF_TILE_MAX, AlphaUpscale,
    AvifTiling, AvifTune, CameraColour, CameraProfile, CheckReport, Chroma, ChromaUpsample,
    ColourReport, CoreMlCache, CoreMlCacheUse, CoreMlFormat, CoreMlUnits, DecodeReduce, Depth,
    Dither, DngCompression, DngCrop, DngOpcodeLine, DngOpcodes, DngWritten, Encode, EnhanceStep,
    ExecutionProvider, Highlights, InputFormat, Inspect, JpegReconstruct, LinearDngCompression,
    LossReport, MaskProbe, MetadataPolicy, OpcodeUse, PixelSample, PixelSpec, PngCompression,
    PngFilter, ProfileIlluminant, ProfileLight, RawMode, RawResolution, RawWhiteBalance, Resampler,
    Resize, SdrRendition, Sink, Source, Subsampling, TiffCompression, UpscalerRef, YCbCrMatrix,
};
pub use retouch::suggest::{HealSourceReport, HealSourceScore};
pub use retouch::{
    AiRemove, Catchlight, ContentFill, Ellipse, PetEye, RedEye, Retouch, RetouchStep, Spot,
    SpotShape,
};
pub use source_info::{
    CameraColourInfo, CameraNameForm, ChromaLocation, ChromaSiting, DngCell, DngGainMap,
    DngGeometry, DngInfo, DngOpcode, DngOpcodeArea, DngOpcodeParams, DngWarpRectilinear2Plane,
    HeifCodec, HeifGrid, HeifInfo, JpegInfo, JxlInfo, PngInfo, RawPreview, RawPreviewFormat,
    ShotLens, TiffInfo, WebpInfo, WhitePoint,
};
pub use svg_import::{
    SvgFontFamily, SvgFonts, SvgImportReport, SvgImportRequest, SvgSlant, SvgWeightAxis,
    UnknownFamily,
};
pub use text::font::{FontAxis, FontData};
pub use text::hyphenate::Hyphenator;
pub use text::layout::{
    Alignment, Baseline, BlockAlign, BoxHeight, JustifyGaps, Laid, LaidLine, LastLine, LineHeight,
    Overflow, PlacedGlyph, TabStops, TextBox, TextMetricsReport,
};
pub use text::shape::{
    AxisRow, Combine, Direction, FeatureRow, Language, ScriptChoice, Span, VerticalForm,
};
pub use text::web_font::FontFormat;
pub use text::{Flow, Glyph, GlyphStyle, GlyphTurn, GlyphsValue, Hyphen, Paragraph, Stage};
pub use time::{FrameRate, Rational, Speed, SpeedKey, Time, read_timecode, timecode};
pub use upright::{GuideLine, UprightMode, UprightReport};
pub use vector_ops::{BoolOp, WidthProfile};
pub use video::{
    AudioClip, AudioTrack, Between, Clip, ClipSource, Easing, ExportManifest, FrameSource,
    Keyframe, Lerp, ManifestEntry, Param, Side, Timeline, Track, Transition, TransitionKind,
    VideoTrack,
};
/// The `wgpu` the engine is built on: what [`GpuSession::on_device`] and
/// [`GpuTexture::of_wgpu`] take is this version's.
#[cfg(feature = "gpu")]
pub use wgpu;

/// This engine's version, as its `Cargo.toml` states it. A binding reports it
/// so a host can check the compiled library is the release it expects.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Read a source's bytes, plus a name to use in error messages and inside a DNG.
/// Takes the source by value so an in-memory source is moved rather than copied —
/// these buffers are frequently tens of megabytes.
pub(crate) fn read_source(source: Source) -> Result<(Vec<u8>, String), PixlError> {
    match source {
        Source::Path(p) => {
            let data = std::fs::read(&p).map_err(|e| PixlError::io(&p, e))?;
            let name = std::path::Path::new(&p)
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .unwrap_or(p);
            Ok((data, name))
        }
        Source::Bytes(b) => Ok((b, "memory".to_string())),
    }
}

/// Write the output. The last thing every conversion does, after its last
/// cancel check: a cancelled call never reaches it, so it leaves no file. A
/// path is written whole or not at all (`atomic_write`, Pass 114).
fn write_sink(sink: &Sink, bytes: Vec<u8>) -> Result<(u64, Option<Vec<u8>>), PixlError> {
    let len = bytes.len() as u64;
    match sink {
        Sink::Path(p) => {
            atomic_write::write_atomic(p, &bytes)?;
            Ok((len, None))
        }
        Sink::Bytes => Ok((len, Some(bytes))),
    }
}

/// What one arm of the probe worked out. Kept local: it exists only to keep the
/// per-format arms readable and to stop them inventing metadata they do not have.
struct Probed {
    input: InputFormat,
    width: u32,
    height: u32,
    channels: u8,
    depth: Depth,
    /// Significant bits per sample in the file, which can be narrower than the
    /// storage depth (a 10-bit HEIF stored in 16-bit samples).
    bits: u8,
    meta: Meta,
    is_raw_mosaic: bool,
    raw_cfa: Option<raw::demosaic_model::RawCfa>,
    /// RAW carries its orientation in what LibRaw parsed (the camera's tag, or
    /// its maker note) rather than in a blob PIXL hands back, so each arm
    /// reports it directly.
    has_exif: bool,
    /// The orientation still to apply to the decoded frame (see
    /// `SourceInfo::orientation`).
    orientation: Option<u16>,
    /// A RAW's orientation as the camera states it (LibRaw's reading of its
    /// tag or maker note); `None` for the formats whose EXIF blob says it.
    stated_orientation: Option<u16>,
    /// What the file says about its own encoding, for its own format only.
    encoding: Encoding,
    /// The camera's as-shot white; RAW only.
    as_shot_white: Option<WhitePoint>,
    /// The camera colour `CameraColour::Container` develops with; RAW only.
    camera_profile: Option<CameraProfile>,
    /// The camera's names and the database versions holding it; RAW only.
    camera_colour: Option<source_info::CameraColourInfo>,
    /// What a RAW's own metadata says about the lens; the EXIF blob is read
    /// for every other format.
    raw_lens: Option<ShotLens>,
}

/// The per-format encoding records, exactly one of which is `Some`.
#[derive(Default)]
struct Encoding {
    jpeg: Option<JpegInfo>,
    heif: Option<HeifInfo>,
    png: Option<PngInfo>,
    webp: Option<WebpInfo>,
    jxl: Option<JxlInfo>,
    tiff: Option<TiffInfo>,
    dng: Option<DngInfo>,
    /// A master cache's record (a JPEG XL with PIXL's `pixl` box).
    master_cache: Option<MasterCacheInfo>,
    /// A RAW's embedded previews (OBS-1); empty for every other format.
    raw_previews: Vec<source_info::RawPreview>,
}

/// Inspect a source without converting it: what it is, how big, what metadata it
/// carries and what it says about its own colour. This is how a caller learns
/// which `InputFormat` to put in a request — `convert` itself never guesses.
pub fn probe(source: Source) -> Result<SourceInfo, PixlError> {
    let (data, _) = read_source(source)?;
    let bytes = data.len() as u64;
    let detected = decode::sniff(&data);

    let probed = match detected {
        "jpeg" => probe_jpeg(&data)?,
        "png" => probe_png(&data)?,
        "heif" => probe_heif(&data)?,
        "jxl" => probe_jxl(&data)?,
        "webp" => probe_webp(&data)?,
        "psd" => probe_psd(&data)?,
        "gif" => probe_gif(&data)?,
        // TIFF and RAW are the same container family. An ordinary image
        // directory first is a TIFF (LibRaw would claim one carrying a
        // camera's Make); anything else is a RAW first, LibRaw being the one
        // that tells a sensor mosaic from an ordinary TIFF.
        "tiff-or-raw" if exif::looks_like_plain_tiff(&data) => {
            probe_tiff(&data).or_else(|_| probe_raw(&data))?
        }
        // A DNG is a RAW, read by PIXL's own reader. Without `raw` nothing can
        // tell another of these from a camera's file, so it is refused too
        // rather than reported as the TIFF it is not.
        "tiff-or-raw" if dng::read::is_dng(&data) || !cfg!(feature = "raw") => probe_raw(&data)?,
        "tiff-or-raw" => probe_raw(&data).or_else(|_| probe_tiff(&data))?,
        "raw" => probe_raw(&data)?,
        other => {
            return Err(PixlError::unsupported(
                "probe",
                format!("unrecognised container ({other})"),
            ));
        }
    };

    let resolved = color::resolve(
        probed.meta.icc.as_deref(),
        probed.meta.cicp,
        color::apply::fallback_for(probed.input),
    );
    let gain_map = gainmap::read::find(probed.input, &data)?.map(|f| f.info());

    Ok(SourceInfo {
        format: detected.to_string(),
        input: probed.input,
        width: probed.width,
        height: probed.height,
        channels: probed.channels,
        depth: probed.depth,
        bits: probed.bits,
        bytes,
        has_exif: probed.has_exif,
        has_icc: probed.meta.icc.is_some(),
        has_xmp: probed.meta.xmp.is_some(),
        has_cicp: probed.meta.cicp.is_some(),
        has_iptc: probed.meta.iptc.is_some(),
        colour: resolved.describe(),
        colour_source: resolved.source,
        transfer: resolved.signal_transfer(),
        peak_nits: probed.meta.peak_nits,
        orientation: probed.orientation,
        // A RAW's orientation is LibRaw's reading of the camera's, not a tag
        // in a blob PIXL hands back.
        exif_orientation: probed
            .stated_orientation
            .or_else(|| orientation_of(&probed.meta)),
        is_raw_mosaic: probed.is_raw_mosaic,
        raw_cfa: probed.raw_cfa,
        jpeg: probed.encoding.jpeg,
        heif: probed.encoding.heif,
        png: probed.encoding.png,
        webp: probed.encoding.webp,
        jxl: probed.encoding.jxl,
        tiff: probed.encoding.tiff,
        dng: probed.encoding.dng,
        master_cache: probed.encoding.master_cache,
        raw_previews: probed.encoding.raw_previews,
        as_shot_white: probed.as_shot_white,
        camera_profile: probed.camera_profile,
        camera_colour: probed.camera_colour,
        gain_map,
        lens: probed
            .raw_lens
            .or_else(|| probed.meta.exif.as_deref().and_then(exif::shot_lens)),
    })
}

/// A file's header read by the decoder `input` names (no sniffing, no
/// pixel decoded): the decoded frame's `(width, height)` and the file's
/// metadata. A RAW, a master cache and a GPU frame are not read here.
pub(crate) fn probe_declared(
    input: InputFormat,
    data: &[u8],
) -> Result<(u32, u32, Meta), PixlError> {
    let probed = match input {
        InputFormat::Jpeg => probe_jpeg(data)?,
        InputFormat::Png => probe_png(data)?,
        InputFormat::Heif => probe_heif(data)?,
        InputFormat::Jxl => probe_jxl(data)?,
        InputFormat::Tiff => probe_tiff(data)?,
        InputFormat::WebP => probe_webp(data)?,
        InputFormat::Psd => probe_psd(data)?,
        InputFormat::Gif => probe_gif(data)?,
        InputFormat::Raw | InputFormat::MasterCache => {
            return Err(PixlError::invalid(
                "input",
                format!(
                    "{} is not read by a decoder of pixels: use RawDecode or MasterCacheSource",
                    input.name()
                ),
            ));
        }
    };
    Ok((probed.width, probed.height, probed.meta))
}

/// The source's gain map, held to what the request says about it: `gain_map`
/// is required exactly when the file carries one, and refused otherwise.
pub(crate) fn gain_map_of(
    input: InputFormat,
    data: &[u8],
    mode: Option<&GainMapMode>,
) -> Result<Option<gainmap::read::Found>, PixlError> {
    let found = gainmap::read::find(input, data)?;
    match (&found, mode) {
        (Some(f), None) => Err(PixlError::invalid(
            "gain_map",
            format!(
                "this file carries a gain map ({:?}, {}×{}, {} channel(s)), so it has two renditions — set gain_map to GainMapMode::Base to read the base as stored, or GainMapMode::Apply to read the HDR rendition",
                f.kind, f.width, f.height, f.channels
            ),
        )),
        (None, Some(_)) => Err(PixlError::invalid(
            "gain_map",
            "this file carries no gain map — set gain_map to None",
        )),
        _ => Ok(found),
    }
}

/// `GainMapMode::Apply`: the base and its map made into the HDR rendition, a
/// float frame the HDR paths take in unchanged. `Base` (or no map) leaves
/// the decoded base as it is.
pub(crate) fn apply_gain_map(
    img: Image,
    data: &[u8],
    found: Option<&gainmap::read::Found>,
    mode: Option<&GainMapMode>,
    input: InputFormat,
    threads: usize,
    cap: limits::Cap<'_>,
) -> Result<(Pixels, Option<GainMapRead>), PixlError> {
    match (found, mode) {
        (
            Some(found),
            Some(GainMapMode::Apply {
                headroom_stops,
                signal,
            }),
        ) => {
            // The map is decoded only to be applied, and refused by the cap
            // from the size its container states.
            cap.at("gain_map")
                .check(u64::from(found.width), u64::from(found.height))?;
            // A HEIF map is decoded at its stored size before any `clap`.
            if let gainmap::read::Location::HeifItem(id) = found.location
                && let Some((w, h)) = decode::heif::item_properties(data, id)
                    .and_then(|props| decode::heif::stored_size(&props))
            {
                cap.at("gain_map").check(u64::from(w), u64::from(h))?;
            }
            let map =
                gainmap::read::decode_map(data, found, resize::colour_channels(img.channels))?;
            let (frame, read) = gainmap::apply::apply(
                img,
                found,
                map,
                *headroom_stops,
                signal,
                color::apply::fallback_for(input),
                threads,
            )?;
            Ok((Pixels::Float(frame), Some(read)))
        }
        _ => Ok((Pixels::Int(img), None)),
    }
}

fn orientation_of(meta: &Meta) -> Option<u16> {
    meta.exif.as_deref().and_then(metadata::orientation)
}

fn probe_jpeg(data: &[u8]) -> Result<Probed, PixlError> {
    let header = jpeg_sys::header(data, "turbojpeg header")?;
    let meta = decode::jpeg_meta(data)?;
    let jpeg = decode::jpeg::jpeg_info(data)?;
    Ok(Probed {
        input: InputFormat::Jpeg,
        width: header.width,
        height: header.height,
        channels: header.channels(),
        depth: Depth::Eight,
        bits: 8,
        has_exif: meta.exif.is_some(),
        orientation: orientation_of(&meta),
        meta,
        is_raw_mosaic: false,
        raw_cfa: None,
        as_shot_white: None,
        camera_profile: None,
        camera_colour: None,
        stated_orientation: None,
        raw_lens: None,
        encoding: Encoding {
            jpeg: Some(jpeg),
            ..Encoding::default()
        },
    })
}

fn probe_png(data: &[u8]) -> Result<Probed, PixlError> {
    let mut decoder = png::Decoder::new(std::io::Cursor::new(data));
    // The decoder's own expansion (palette, sub-byte grey, tRNS), so that
    // the probe states the frame a decode returns. `png_info` still states
    // the file's colour type and depth.
    decoder.set_transformations(png::Transformations::EXPAND);
    let reader = decoder
        .read_info()
        .map_err(|e| PixlError::decode(InputFormat::Png, e))?;
    let info = reader.info();
    let meta = decode::png::png_meta(data, info)?;
    let png = decode::png::png_info(info);
    let (color_type, bit_depth) = reader.output_color_type();
    let depth = match bit_depth {
        png::BitDepth::Sixteen => Depth::Sixteen,
        _ => Depth::Eight,
    };
    Ok(Probed {
        input: InputFormat::Png,
        width: info.width,
        height: info.height,
        channels: color_type.samples() as u8,
        depth,
        bits: depth.bits() as u8,
        has_exif: meta.exif.is_some(),
        orientation: orientation_of(&meta),
        meta,
        is_raw_mosaic: false,
        raw_cfa: None,
        as_shot_white: None,
        camera_profile: None,
        camera_colour: None,
        stated_orientation: None,
        raw_lens: None,
        encoding: Encoding {
            png: Some(png),
            ..Encoding::default()
        },
    })
}

fn probe_heif(data: &[u8]) -> Result<Probed, PixlError> {
    let decode::heif::Header {
        width,
        height,
        alpha,
        bits,
        meta,
    } = decode::heif::header(data)?;
    let heif = decode::heif::heif_info(data)?;
    // A decode hands back the frame already turned by the file's `irot` /
    // `imir` (and `width`/`height` are of that frame), so nothing is left to
    // apply: the file's own EXIF tag stays visible as `exif_orientation`.
    let orientation = if decode::heif::decode_turns_the_frame(data) {
        Some(1)
    } else {
        orientation_of(&meta)
    };
    Ok(Probed {
        input: InputFormat::Heif,
        width,
        height,
        channels: if alpha { 4 } else { 3 },
        depth: if bits > 8 {
            Depth::Sixteen
        } else {
            Depth::Eight
        },
        bits,
        has_exif: meta.exif.is_some(),
        orientation,
        meta,
        is_raw_mosaic: false,
        raw_cfa: None,
        as_shot_white: None,
        camera_profile: None,
        camera_colour: None,
        stated_orientation: None,
        raw_lens: None,
        encoding: Encoding {
            heif,
            ..Encoding::default()
        },
    })
}

fn probe_jxl(data: &[u8]) -> Result<Probed, PixlError> {
    let info = decode::jxl::probe_jxl(data)?;
    let jxl = decode::jxl::jxl_info(&info);
    // A master cache is a JPEG XL that a render reads as one.
    let master_cache = match &info.pixl {
        Some(pixl) => Some(master_cache::record(Some(pixl))?.info(info.channels)),
        None => None,
    };
    Ok(Probed {
        input: if master_cache.is_some() {
            InputFormat::MasterCache
        } else {
            InputFormat::Jxl
        },
        width: info.width,
        height: info.height,
        channels: info.channels,
        depth: info.depth,
        bits: info.bits,
        has_exif: info.meta.exif.is_some(),
        // A turned codestream follows HEIF's rule: the decode is upright,
        // and the Exif tag stays visible as `exif_orientation`.
        orientation: if info.turned {
            Some(1)
        } else {
            orientation_of(&info.meta)
        },
        meta: info.meta,
        is_raw_mosaic: false,
        raw_cfa: None,
        as_shot_white: None,
        camera_profile: None,
        camera_colour: None,
        stated_orientation: None,
        raw_lens: None,
        encoding: Encoding {
            jxl: Some(jxl),
            master_cache,
            ..Encoding::default()
        },
    })
}

fn probe_tiff(data: &[u8]) -> Result<Probed, PixlError> {
    let (width, height, channels, depth, bits, meta) = decode::tiff::probe_tiff(data)?;
    let tiff = decode::tiff::tiff_info(data)?;
    Ok(Probed {
        input: InputFormat::Tiff,
        width,
        height,
        channels,
        depth,
        bits,
        has_exif: meta.exif.is_some(),
        orientation: orientation_of(&meta),
        meta,
        is_raw_mosaic: false,
        raw_cfa: None,
        as_shot_white: None,
        camera_profile: None,
        camera_colour: None,
        stated_orientation: None,
        raw_lens: None,
        encoding: Encoding {
            tiff: Some(tiff),
            ..Encoding::default()
        },
    })
}

fn probe_psd(data: &[u8]) -> Result<Probed, PixlError> {
    let (width, height, channels, depth, bits, meta) = decode::psd::probe_psd(data)?;
    Ok(Probed {
        input: InputFormat::Psd,
        width,
        height,
        channels,
        depth,
        bits,
        has_exif: meta.exif.is_some(),
        orientation: orientation_of(&meta),
        meta,
        is_raw_mosaic: false,
        raw_cfa: None,
        as_shot_white: None,
        camera_profile: None,
        camera_colour: None,
        stated_orientation: None,
        raw_lens: None,
        encoding: Encoding::default(),
    })
}

fn probe_gif(data: &[u8]) -> Result<Probed, PixlError> {
    let (width, height, channels, meta) = decode::gif::probe_gif(data)?;
    Ok(Probed {
        input: InputFormat::Gif,
        width,
        height,
        channels,
        depth: Depth::Eight,
        bits: 8,
        has_exif: meta.exif.is_some(),
        orientation: orientation_of(&meta),
        meta,
        is_raw_mosaic: false,
        raw_cfa: None,
        as_shot_white: None,
        camera_profile: None,
        camera_colour: None,
        stated_orientation: None,
        raw_lens: None,
        encoding: Encoding::default(),
    })
}

fn probe_webp(data: &[u8]) -> Result<Probed, PixlError> {
    let (width, height, channels, meta) = decode::webp::probe_webp(data)?;
    let webp = decode::webp::webp_info(data)?;
    Ok(Probed {
        input: InputFormat::WebP,
        width,
        height,
        channels,
        depth: Depth::Eight,
        bits: 8,
        has_exif: meta.exif.is_some(),
        orientation: orientation_of(&meta),
        meta,
        is_raw_mosaic: false,
        raw_cfa: None,
        as_shot_white: None,
        camera_profile: None,
        camera_colour: None,
        stated_orientation: None,
        raw_lens: None,
        encoding: Encoding {
            webp: Some(webp),
            ..Encoding::default()
        },
    })
}

fn probe_raw(data: &[u8]) -> Result<Probed, PixlError> {
    // Container and geometry only — LibRaw decodes no photosite — plus the
    // camera's as-shot white.
    let raw = raw::probe(data)?;
    // Every call turns a RAW upright as it develops, so what `probe` reports
    // is that upright frame: the stored sensor turned (sides swapped for
    // EXIF 5–8), nothing left to apply, and the camera's value beside it.
    let (width, height) = if (5..=8).contains(&raw.orientation) {
        (raw.height, raw.width)
    } else {
        (raw.width, raw.height)
    };
    Ok(Probed {
        input: InputFormat::Raw,
        width,
        height,
        channels: raw.cpp,
        depth: Depth::Sixteen,
        bits: raw.bits,
        // The camera's EXIF, as LibRaw's parser met it; a developed frame
        // carries it as a blob (`raw::exif`).
        has_exif: raw.has_metadata,
        orientation: Some(1),
        meta: Meta::default(),
        is_raw_mosaic: true,
        raw_cfa: raw.cfa,
        // Nothing outputs RAW, so there is no encoding record to match; a
        // DNG states what it is.
        encoding: Encoding {
            dng: raw.dng,
            raw_previews: raw.previews,
            ..Encoding::default()
        },
        as_shot_white: raw.as_shot_white,
        camera_profile: raw.camera_profile,
        camera_colour: raw.camera_colour,
        stated_orientation: Some(raw.orientation),
        raw_lens: raw.lens,
    })
}

/// Run one conversion, exactly as specified: the request lowered onto the
/// graph over what `probe` finds, rendered and written
/// ([`graph::lower::convert::render_convert_request`]). A field the graph
/// does not lower is refused by name; the byte-exact transcodes are
/// [`transcode`]'s.
pub fn convert(
    request: ConvertRequest,
) -> Result<graph::lower::convert::ConvertGraphReport, PixlError> {
    graph::lower::convert::render_convert_request(request)
}

/// The byte-exact transcodes, outside the graph (they never decode a
/// pixel): a JPEG repacked into JPEG XL (`JxlJpegRepack`), the original
/// JPEG rebuilt from such a JPEG XL (`JpegFromJxl`), and a RAW's mosaic
/// written as a DNG (`Dng`). Every other encoding is a graph's
/// (`graph::lower::convert`), refused here by `encode`.
pub fn transcode(mut request: ConvertRequest) -> Result<TranscodeReport, PixlError> {
    match &request.encode {
        Encode::Dng { .. } | Encode::JxlJpegRepack { .. } | Encode::JpegFromJxl => {}
        Encode::JxlLossy { .. }
        | Encode::JxlLossless { .. }
        | Encode::Jpeg { .. }
        | Encode::Png { .. }
        | Encode::Avif { .. }
        | Encode::Tiff { .. }
        | Encode::WebP { .. }
        | Encode::LinearDng { .. }
        | Encode::Pixels { .. }
        | Encode::MasterCache { .. } => {
            return Err(PixlError::invalid(
                "encode",
                "this encoding decodes pixels — lower the request to a graph",
            ));
        }
    }
    request.validate()?;
    let token = request.cancel.take();
    let cancel = Cancel::of(token.as_ref());
    cancel.check("decode")?;
    let source = std::mem::replace(&mut request.source, Source::Bytes(Vec::new()));
    let from_path = matches!(source, Source::Path(_));
    let (data, name) = read_source(source)?;
    let name = if from_path { name } else { String::new() };
    let input_bytes = data.len() as u64;
    decode::check_declared(request.input, &data)?;
    match &request.encode {
        Encode::Dng { .. } => convert_dng(&request, data, &name, input_bytes, cancel),
        Encode::JxlJpegRepack { effort, threads } => {
            convert_repack(&request, data, input_bytes, *effort, *threads, cancel)
        }
        Encode::JpegFromJxl => convert_jpeg_from_jxl(&request, data, input_bytes, cancel),
        Encode::JxlLossy { .. }
        | Encode::JxlLossless { .. }
        | Encode::Jpeg { .. }
        | Encode::Png { .. }
        | Encode::Avif { .. }
        | Encode::Tiff { .. }
        | Encode::WebP { .. }
        | Encode::LinearDng { .. }
        | Encode::Pixels { .. }
        | Encode::MasterCache { .. } => Err(PixlError::invariant("encode", "refused above")),
    }
}

/// The colour report for a path that never looks at colour at all.
fn passthrough_color(space: &str) -> ColourReport {
    ColourReport {
        space: space.to_string(),
        source: ColourSource::Assumed,
        icc_written: false,
        cicp_written: false,
    }
}

fn convert_dng(
    request: &ConvertRequest,
    data: Vec<u8>,
    name: &str,
    input_bytes: u64,
    cancel: Cancel,
) -> Result<TranscodeReport, PixlError> {
    // A DNG carries the camera's own EXIF and nothing else. Rather than
    // quietly ignoring half the policy, say so and let the caller decide.
    if request.metadata != MetadataPolicy::dng() {
        return Err(PixlError::unsupported(
            "metadata policy on DNG",
            "a DNG always carries the camera's EXIF and carries no ICC, XMP or IPTC — set metadata to MetadataPolicy::dng()",
        ));
    }

    let Encode::Dng {
        compression,
        embed_original,
        preview,
        thumbnail,
        crop,
        apply_scaling,
        predictor,
        index,
    } = request.encode
    else {
        return Err(PixlError::encode("dng", "expected Encode::Dng"));
    };
    let start = Instant::now();
    let (bytes, written) = raw::to_dng(
        &data,
        name,
        &dng::write::Options {
            compression,
            predictor,
            embed_original,
            preview,
            thumbnail,
            crop,
            apply_scaling,
        },
        index,
        request.threads as usize,
        cancel,
        limits::Cap::new(request.limits.as_ref(), "source"),
    )?;
    let encode_ms = start.elapsed().as_millis() as u64;
    cancel.check("encode")?;

    let (output_bytes, output) = write_sink(&request.sink, bytes)?;
    let mut loss = LossReport::bit_exact(16);
    if apply_scaling {
        // Each value rescaled and rounded to 16 bits, clipped at both ends.
        loss.quantisations = u32::from(!written.floating_point);
    }
    Ok(TranscodeReport {
        input_bytes,
        output_bytes,
        // The stored raw image, as written.
        width: written.width,
        height: written.height,
        channels: written.samples_per_pixel,
        depth: if written.floating_point {
            Depth::F32
        } else {
            Depth::Sixteen
        },
        encode_ms,
        output,
        metadata_written: MetadataPolicy::dng(),
        // A DNG's colour is its ColorMatrix tags: the camera's.
        colour: passthrough_color("camera colour matrix (the DNG's ColorMatrix tags)"),
        loss,
        dng: Some(written),
    })
}

fn convert_repack(
    request: &ConvertRequest,
    data: Vec<u8>,
    input_bytes: u64,
    effort: u8,
    threads: u32,
    cancel: Cancel,
) -> Result<TranscodeReport, PixlError> {
    if request.metadata != MetadataPolicy::preserve_all() {
        return Err(PixlError::unsupported(
            "metadata policy on jxl-jpeg-repack",
            "the repack reproduces the JPEG bit-for-bit and cannot drop its metadata — set metadata to preserve_all(), or use JxlLossless to re-encode the pixels instead",
        ));
    }

    let header = jpeg_sys::header(&data, "turbojpeg header")?;
    // libjxl holds the JPEG's coefficients while it repacks them.
    limits::Cap::new(request.limits.as_ref(), "source")
        .check(u64::from(header.width), u64::from(header.height))?;
    let meta = decode::jpeg_meta(&data)?;
    let present = meta.present();
    let resolved = color::resolve(
        meta.icc.as_deref(),
        meta.cicp,
        color::apply::fallback_for(InputFormat::Jpeg),
    );
    // Item 79: the repack carries the profile bit for bit, so one that
    // doesn't describe the pixels would be written as it is.
    color::cms::check_embedded(
        &resolved,
        header.channels(),
        "encode",
        "the repack keeps the file's description bit for bit and can't correct it — re-encode with Encode::JxlLossless and colour: ColourPolicy::Assign { to } (stating what the pixels are)",
    )?;

    cancel.check("encode")?;
    let start = Instant::now();
    let bytes = encode::jxl::repack_jpeg(&data, effort, threads)?;
    let encode_ms = start.elapsed().as_millis() as u64;
    cancel.check("encode")?;

    let (output_bytes, output) = write_sink(&request.sink, bytes)?;
    Ok(TranscodeReport {
        input_bytes,
        output_bytes,
        width: header.width,
        height: header.height,
        channels: header.channels(),
        depth: Depth::Eight,
        encode_ms,
        output,
        metadata_written: present,
        colour: ColourReport {
            space: resolved.describe(),
            source: resolved.source,
            icc_written: present.icc,
            cicp_written: false,
        },
        loss: LossReport::bit_exact(8),
        dng: None,
    })
}

/// Recover the original JPEG from a JXL that carries reconstruction data.
///
/// Byte-for-byte exact or an error — there is no lossy fallback here, because
/// silently re-encoding would turn a lossless request into a lossy result.
fn convert_jpeg_from_jxl(
    request: &ConvertRequest,
    data: Vec<u8>,
    input_bytes: u64,
    cancel: Cancel,
) -> Result<TranscodeReport, PixlError> {
    if request.metadata != MetadataPolicy::preserve_all() {
        return Err(PixlError::unsupported(
            "metadata policy on jpeg-from-jxl",
            "the reconstruction reproduces the original JPEG bit-for-bit and cannot drop its metadata — set metadata to preserve_all()",
        ));
    }

    // libjxl rebuilds the JPEG's coefficients for the frame its basic info
    // states.
    if request.limits.is_some() {
        let info = decode::jxl::probe_jxl(&data)?;
        limits::Cap::new(request.limits.as_ref(), "source")
            .check(u64::from(info.width), u64::from(info.height))?;
    }
    cancel.check("encode")?;
    let start = Instant::now();
    let bytes = decode::reconstruct_jpeg(&data)?;
    let encode_ms = start.elapsed().as_millis() as u64;
    cancel.check("encode")?;

    // Report what the recovered JPEG actually is, read back from the bytes
    // themselves rather than assumed from the JXL's header.
    let header = jpeg_sys::header(&bytes, "turbojpeg header")?;
    let meta = decode::jpeg_meta(&bytes)?;
    let present = meta.present();
    let resolved = color::resolve(
        meta.icc.as_deref(),
        meta.cicp,
        color::apply::fallback_for(InputFormat::Jpeg),
    );
    // Item 79: the reconstruction is the original JPEG, its profile with it.
    color::cms::check_embedded(
        &resolved,
        header.channels(),
        "encode",
        "the reconstruction reproduces the original JPEG bit for bit and can't correct its description — decode the JXL with another Encode and colour: ColourPolicy::Assign { to } (stating what the pixels are)",
    )?;
    // Last check, immediately before the write, as every sibling path
    // does: a token cancelled during the header/profile work above must
    // still mean nothing was written.
    cancel.check("encode")?;

    let (output_bytes, output) = write_sink(&request.sink, bytes)?;
    Ok(TranscodeReport {
        input_bytes,
        output_bytes,
        width: header.width,
        height: header.height,
        channels: header.channels(),
        depth: Depth::Eight,
        encode_ms,
        output,
        metadata_written: present,
        colour: ColourReport {
            space: resolved.describe(),
            source: resolved.source,
            icc_written: present.icc,
            cicp_written: false,
        },
        loss: LossReport::bit_exact(8),
        dng: None,
    })
}

pub(crate) mod anim;
pub(crate) mod keying;
pub(crate) mod svg_import;
pub(crate) mod tracking;
