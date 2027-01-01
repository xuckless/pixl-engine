//! The request model. Everything PIXL does is stated here by the caller;
//! nothing in this module has a `Default`, an `Auto` variant, or a fallback.

use crate::analyze::{Measure, MeasureAt};
use crate::cancel::CancelToken;
use crate::color::grade::{Grade, GradeOp, OutputSharpen};
use crate::color::master::{Ceiling, MasterPeak, MasterReach};
use crate::color::{
    ColorPolicy, ColorSource, ColorSpaceRef, ExpandOperator, GamutMap, HdrWorking, RenderingIntent,
    ToneMapMode, ToneMapOperator,
};
use crate::error::PixlError;
use crate::framing::{Framing, Region};

/// Where the input bytes come from.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Source {
    /// A file on this machine, by path.
    Path(String),
    /// The whole file, already in memory.
    Bytes(Vec<u8>),
}

/// Where the output bytes go. `Bytes` returns them in `ConvertReport::output`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Sink {
    /// Write the file at this path, atomically.
    Path(String),
    /// Return the bytes in the report rather than writing a file.
    Bytes,
}

/// The decoder the caller wants used. PIXL never infers this — use [`crate::probe`]
/// to find out what a file is, then say so.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum InputFormat {
    /// JPEG.
    Jpeg,
    /// PNG.
    Png,
    /// HEIF family: HEIC (HEVC) and AVIF (AV1) both land here.
    Heif,
    /// JPEG XL.
    Jxl,
    /// TIFF.
    Tiff,
    /// WebP.
    WebP,
    /// A Photoshop document (PSD 8BPS version 1, or PSB version 2, 8-bit).
    /// PIXL reads the layered document composited, or its merged image
    /// when it has no layers.
    Psd,
    /// A GIF (87a/89a). PIXL reads stills: an animated GIF decodes as its
    /// final composited frame (see `src/decode/gif.rs`).
    Gif,
    /// An undemosaiced sensor mosaic. Needs an explicit [`RawMode`] to become pixels.
    Raw,
    /// PIXL's master cache, made by [`Encode::MasterCache`]: the master
    /// after the optics. The render resumes where the cache was made, and
    /// its output is the render from the original, byte for byte.
    MasterCache,
}

impl InputFormat {
    pub(crate) fn name(self) -> &'static str {
        match self {
            InputFormat::Jpeg => "jpeg",
            InputFormat::Png => "png",
            InputFormat::Heif => "heif",
            InputFormat::Jxl => "jxl",
            InputFormat::Tiff => "tiff",
            InputFormat::WebP => "webp",
            InputFormat::Psd => "psd",
            InputFormat::Gif => "gif",
            InputFormat::Raw => "raw",
            InputFormat::MasterCache => "master-cache",
        }
    }
}

/// Bits per sample of a decoded buffer. This is *storage* width — a 10-bit HEIF
/// is decoded into `Sixteen` with its samples spread across the full range.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Depth {
    /// 8-bit unsigned integers.
    Eight,
    /// 16-bit unsigned integers, `0..=65535` full scale.
    Sixteen,
    /// 32-bit IEEE float, native-endian inside PIXL, **unbounded**: `1.0` is
    /// the nominal top of the encoding, and values above it (highlights) and
    /// below `0.0` (colours outside the primaries) are kept. What a
    /// `RawMode::Scene` develop and a float TIFF produce. Nothing rounds on
    /// the way into it, and nothing clamps; a sink that has no float mode
    /// refuses it by `pixel.depth` (only TIFF has one).
    F32,
}

impl Depth {
    pub(crate) fn bytes(self) -> usize {
        match self {
            Depth::Eight => 1,
            Depth::Sixteen => 2,
            Depth::F32 => 4,
        }
    }

    pub(crate) fn bits(self) -> u32 {
        match self {
            Depth::Eight => 8,
            Depth::Sixteen => 16,
            Depth::F32 => 32,
        }
    }
}

/// Target geometry. `Scale` multiplies both axes and rounds to the nearest pixel.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Resize {
    /// Keep the source's size.
    None,
    /// Resize to exactly this size, ignoring the aspect ratio. A zero side is
    /// refused by `resize`.
    Exact {
        /// Output width in pixels, at least 1.
        width: u32,
        /// Output height in pixels, at least 1.
        height: u32,
    },
    /// Multiply both sides by one factor, each rounded and at least 1 pixel.
    Scale {
        /// Positive and finite; refused by `resize.factor` otherwise.
        factor: f32,
    },
}

/// Resampling kernel. Ignored when `Resize::None`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Resampler {
    /// Nearest neighbour: each output pixel takes one source pixel.
    Nearest,
    /// Bilinear (triangle) filter.
    Bilinear,
    /// Catmull-Rom cubic.
    CatmullRom,
    /// Lanczos with a radius of three lobes.
    Lanczos3,
    /// The generative upscaler: a caller-supplied super-resolution model named
    /// in [`ConvertRequest::upscaler`]. An ONNX model needs the `enhance` build
    /// feature; without it the request is refused as `NotImplemented`, never quietly
    /// resampled instead.
    Ai,
}

/// Where a caller-supplied model executes. Named by the caller, like every
/// other knob: PIXL does not probe the machine and does not fall back to the
/// CPU when the named provider is unavailable — that is an error.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ExecutionProvider {
    /// ONNX Runtime's CPU kernels.
    Cpu,
    /// Apple CoreML (macOS, iOS). Needs an ONNX Runtime built with it. The
    /// options are CoreML's own, stated rather than left to ONNX Runtime's
    /// defaults, because they decide precision: the Neural Engine computes in
    /// 16-bit floats, and so may the GPU with `low_precision_gpu`.
    CoreMl {
        /// Which compute units may run the model.
        units: CoreMlUnits,
        /// The model format CoreML compiles.
        format: CoreMlFormat,
        /// Only hand CoreML the parts of the graph with static input shapes
        /// (the rest run on ONNX Runtime's CPU kernels).
        static_shapes: bool,
        /// Let the GPU accumulate in 16-bit floats. Faster, less exact.
        low_precision_gpu: bool,
        /// Where CoreML keeps the model it compiled, so a later load of the
        /// same model in the same configuration skips the compile (ONNX
        /// Runtime's `ModelCacheDirectory`, OBS-4). `None` compiles at every
        /// load, as before. Never changes a sample: the cache holds the
        /// compiled model the same load would make.
        cache: Option<CoreMlCache>,
    },
    /// NVIDIA CUDA, on the numbered device.
    Cuda {
        /// The device's index, from 0.
        device: u32,
    },
    /// DirectML (Windows), on the numbered adapter.
    DirectMl {
        /// The adapter's index, from 0.
        device: u32,
    },
}

/// A CoreML compile cache the caller owns (OBS-4).
///
/// The engine never picks the directory and never clears it. Each load uses
/// its own subdirectory of `dir`, named by [`CoreMlCacheUse::key`]: the
/// model file's SHA-256 (`sha256`, verified against the file's bytes at every
/// load), then a digest of everything else that changes what CoreML compiles
/// — the ONNX Runtime version, `units`, `format`, `static_shapes`,
/// `low_precision_gpu`, the graph optimisation and `session.dimensions`. So
/// a model whose weights changed while its graph did not (a retrained PIXL
/// model) never meets a compile of the old weights, which ONNX Runtime's own
/// cache key (the graph's structure and metadata) would allow. The digest
/// covers `model_path`'s bytes only: a graph that keeps its weights in ONNX
/// external-data files beside it is not covered (no roster model does).
/// Clearing the directory is the host's (on a roster update, say); a stale
/// entry is never read, only left.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CoreMlCache {
    /// An existing, writable directory, as an absolute path. Refused by
    /// `….provider.CoreMl.cache.dir` when it is not one.
    pub dir: String,
    /// The model file's SHA-256, 64 lowercase hex digits: the roster's
    /// `sha256` for the file, or the host's own. The engine hashes the file
    /// at every load and refuses a mismatch by
    /// `….provider.CoreMl.cache.sha256` (the time is reported as
    /// `hash_ms`), so the cache's key is always the file it compiled.
    pub sha256: String,
}

/// How a load used its CoreML cache: on a [`ModelSession`] and a
/// benchmark case's report.
///
/// [`ModelSession`]: crate::ai::session::ModelSession
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CoreMlCacheUse {
    /// The subdirectory's name: `<sha256>-<16 hex digits of the
    /// configuration's digest>`.
    pub key: String,
    /// The subdirectory ONNX Runtime was handed: `dir` joined with `key`.
    pub path: String,
    /// The subdirectory existed and held something before this load: an
    /// earlier load compiled into it. Whether CoreML then read it rather
    /// than compiling again is ONNX Runtime's; `load_ms` tells the two
    /// apart.
    pub existed: bool,
    /// Hashing the model file to verify `sha256`.
    pub hash_ms: u64,
}

/// Which of Apple's compute units CoreML may use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum CoreMlUnits {
    /// Every unit CoreML has: CPU, GPU and Neural Engine.
    All,
    /// The CPU and the Neural Engine, never the GPU.
    CpuAndNeuralEngine,
    /// The CPU and the GPU, never the Neural Engine.
    CpuAndGpu,
    /// The CPU alone.
    CpuOnly,
}

/// The CoreML model format ONNX Runtime compiles to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum CoreMlFormat {
    /// Core ML 5 (macOS 12, iOS 15) and later.
    MlProgram,
    /// Core ML 3 and later.
    NeuralNetwork,
}

/// How an alpha channel is enlarged while the colour channels go through the
/// model. Alpha is not colour and models are not trained on it, so the caller
/// says what happens to it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum AlphaUpscale {
    /// Send alpha through the model as a grey image (three identical channels
    /// in, the mean of the three out). Sharp edges, twice the model time.
    Model,
    /// Resample alpha with an ordinary kernel.
    Resample(Resampler),
}

/// The model behind [`Resampler::Ai`] — and, from the enhance chain's next
/// step, an upscale there. Every field is the caller's.
///
/// The model takes one image tensor and returns one `scale` times its size,
/// laid out and scaled as `input` and `output` say (the Real-ESRGAN family is
/// `[1, 3, h, w]`, RGB, `0..=1`, f32 both ways). PIXL checks the declared
/// tensors when the model loads and the produced size on the first tile,
/// and refuses anything else by name.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct UpscalerRef {
    /// The model file and how its session is made.
    pub model: crate::ai::ModelRef,
    /// The encoding pixels are in when the model sees them: `Srgb`
    /// (`PixlRgb` is refused by this field).
    pub model_space: crate::ai::ModelSpace,
    /// How the input tensor is laid out and scaled.
    pub input: crate::ai::TensorSpec,
    /// How the output tensor is laid out and scaled.
    pub output: crate::ai::TensorSpec,
    /// The factor the model was trained at: 2, 3 or 4. Verified against what
    /// the model actually produces.
    pub scale: u8,
    /// The sizes the model takes, and how the image is cut to fit them.
    pub tiling: crate::ai::ModelInput,
    /// What to do when the requested size is not exactly the model's factor:
    /// resample the model's output to the target with this kernel. `None`
    /// makes any mismatch an `InvalidRequest`.
    pub then: Option<Resampler>,
    /// What happens to an alpha channel.
    pub alpha: AlphaUpscale,
}

/// One step of [`ConvertRequest::enhance`]: a pass that turns what the file
/// holds into better pixels before anything else touches them. The chain runs
/// after decode and orientation and before the grade, so a grade, masks,
/// framing and the output resize all see the enhanced frame.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum EnhanceStep {
    /// Rebuild a JPEG from its DCT coefficients rather than decoding it. See
    /// [`JpegReconstruct`]. It *is* the decoder, so it must be the first step,
    /// may appear once, and needs `input: Jpeg`.
    JpegReconstruct(JpegReconstruct),
    /// A restoring model, ×1: denoise, deblur, artifact removal. See
    /// [`crate::ai::EnhancerRef`]. An ONNX model needs the `enhance` build feature.
    Model(crate::ai::EnhancerRef),
    /// A super-resolution model, ×`scale`, before the grade (Lightroom's
    /// Super Resolution): the frame the rest of the request sees is the
    /// enlarged one, so masks, crops and the resize are fractions and sizes
    /// of it. `then` must be `None` — the request's `resize` takes it
    /// anywhere else. An ONNX model needs the `enhance` build feature.
    Upscale(UpscalerRef),
}

/// Rebuild a JPEG's pixels from its quantised DCT coefficients, in `f32`,
/// with no model.
///
/// A JPEG stores each 8×8 block's DCT coefficients rounded to multiples of
/// its quantisation table; the rounding is where blocking, ringing and banding
/// come from, and an 8-bit decoder rounds twice more (the IDCT output and the
/// colour conversion). This step reads the coefficients themselves
/// (libjpeg-turbo's `tj3Transform`, no pixel decode), and chooses among **all
/// images that re-quantise to exactly the file's coefficients** — every
/// coefficient inside `[(q − ½ + δ)·Q, (q + ½ − δ)·Q]`, δ = 0.01 — the one
/// that minimises its total variation, plus `second_order` × the total
/// variation of its gradient, plus `fidelity` × half the squared distance of
/// each AC coefficient from the centre of its interval, in units of the
/// interval. Nothing the file states is changed; only what it leaves open is
/// chosen, and the report counts any coefficient that would re-quantise
/// differently (0 is the proof).
///
/// What the numbers do, measured on three crops of the 16-bit fixture made
/// into 4:2:0 JPEGs at q30, q60 and q92 and on a shallow 16-bit ramp at q50
/// (`tests/jpeg_reconstruct.rs`): with `fidelity` 0 the result is the
/// smoothest consistent image, which removes blocking but also flattens
/// texture the file kept (PSNR below libjpeg's decode); `fidelity` 500 with
/// `second_order` 0.5 and 40 iterations raised PSNR over libjpeg's decode by
/// 0.2–0.9 dB in all nine cases, and turned the ramp's two-code staircase
/// back into a ramp (the sum of squared column steps 32 → 0.35; the true
/// ramp's is 0.31). Large `fidelity` approaches the plain float decode. The
/// right numbers depend on the picture and are the caller's.
///
/// Each component is solved on its own coded grid — chroma at the resolution
/// the file stores it — then brought to the full frame by `chroma`, and
/// YCbCr becomes RGB in floating point (JFIF, ITU-T T.871). The output
/// carries the JPEG's own colour description; it is written at `pixel.depth`,
/// so 16 bits keep the precision the reconstruction recovers.
///
/// `iterations: 0` is the exact float decode: dequantise, inverse DCT, no
/// smoothing — a JPEG without libjpeg's integer rounding.
///
/// Refused by name: a 12-bit, lossless, CMYK or YCCK JPEG, a component
/// sampled at other than 1× or ½× luma's rate on an axis, and an RGB JPEG
/// with subsampled components.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct JpegReconstruct {
    /// Solver iterations, `0..=1000`. 0 is the plain float decode.
    pub iterations: u32,
    /// The weight of the second-order term, `≥ 0`: the total variation of
    /// the gradient. First-order total variation cannot tell a staircase
    /// from a ramp — every monotone profile has the same variation — so it
    /// has no reason to prefer the ramp; this term does, and it keeps smooth
    /// shading from settling into flat patches.
    pub second_order: f32,
    /// How strongly each AC coefficient is held to the centre of its
    /// quantisation interval, `≥ 0`, in units of the interval (so one value
    /// means the same at any JPEG quality). 0 lets the smoothing go as far as
    /// the file allows. DC is never held: block means are where banding
    /// lives, and a ramp needs them free to reach the edges of their
    /// intervals.
    pub fidelity: f32,
    /// How subsampled chroma reaches the full frame. Required exactly when
    /// the file subsamples a component, refused otherwise (the file decides,
    /// so it is checked when the file is read: `enhance[0].chroma`).
    pub chroma: Option<ChromaUpsample>,
}

/// How chroma stored at half resolution is brought to the full frame.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ChromaUpsample {
    /// libjpeg's "fancy" triangle filter, in floating point: each output
    /// sample is ¾ of the nearer stored sample and ¼ of the next one on each
    /// subsampled axis, edges replicated. What every libjpeg decoder shows.
    Triangle,
    /// Chroma follows the reconstructed luminance's edges: a guided filter
    /// (He & Sun's fast form) fitted on the chroma grid — box radius `radius`
    /// in chroma samples, regulariser `epsilon` in (luma / 255)² — its
    /// coefficients brought up with the triangle filter and applied to the
    /// full-resolution luminance. It models chroma as a linear function of
    /// luminance inside each box, so colour edges land where the luminance
    /// edge is, and colour detail that does not follow the luminance inside
    /// a box is averaged away. Measured: on a hard red/blue edge at 4:2:0 the
    /// error beside the edge fell to under a quarter of the triangle
    /// filter's; on the textured fixture at q75, radius 2 with ε 1e-3 cost
    /// 0.8 dB against it.
    LumaGuided {
        /// Box radius in chroma samples, 1–256.
        radius: u32,
        /// Regulariser in (luma / 255)², positive and finite.
        epsilon: f32,
    },
}

/// An explicit pixel conversion applied after resizing. `None` on a field means
/// "leave it alone"; PIXL will not convert depth or channel count on its own,
/// it will report `Unsupported` if the encoder cannot take the buffer as-is.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PixelSpec {
    /// The output's sample depth. `None` keeps the decoded depth.
    pub depth: Option<Depth>,
    /// 1 = grey, 2 = grey+alpha, 3 = RGB, 4 = RGBA.
    pub channels: Option<u8>,
}

impl PixelSpec {
    /// Leaves depth and channel count as they are.
    pub fn keep() -> Self {
        PixelSpec {
            depth: None,
            channels: None,
        }
    }
}

/// How a RAW sensor file becomes displayable pixels.
///
/// Three paths, and none is better in general: `Develop` is a clamped sRGB
/// render, `Scene` is scene-linear and unclamped (for editing into
/// headroom), and the embedded preview is the camera's own rendering. LibRaw
/// decodes the file in all three; everything after the decode is PIXL's.
// `Scene` carries a whole model description (`mosaic_denoise`'s `ModelRef`,
// with its `SessionSpec.dimensions`) and is several times the size of the
// others; a request holds one, so it stays unboxed (as `RetouchStep`).
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum RawMode {
    /// A clamped, display-ready render, 16-bit, in six steps that are the only
    /// knobs it has (`crate::raw::develop` states each one's maths). It runs
    /// `Scene`'s machinery: PPG for a Bayer sensor, Markesteijn for X-Trans,
    /// and for any other filter array — a four-colour sensor included — each
    /// photosite's own value with every other colour the mean of its
    /// neighbours.
    ///
    /// A monochrome sensor has nothing for `white_balance`, `demosaic` or
    /// `calibrate` to act on, and a linear frame (an already demosaiced DNG)
    /// nothing for `demosaic`: there they change nothing.
    Develop {
        /// Rescale black and white levels to the full sample range:
        /// `(v − black) / (white − black)` per photosite position. Off, the
        /// samples are the sensor's own codes (`v / 65535`).
        scaling: bool,
        /// Interpolate the colour filter array. Off yields the raw mosaic as
        /// grey, which `calibrate` cannot act on (refused by `raw.calibrate`).
        demosaic: bool,
        /// Apply the camera's as-shot white balance, on the mosaic, as
        /// per-colour multipliers normalised so the smallest is 1. Refused by
        /// `raw.white_balance` when the file records none.
        white_balance: bool,
        /// Apply the camera's colour (`colour`, weighted at its as-shot
        /// white), taking the frame into sRGB primaries, and the highlight
        /// rule that greys a pixel past clip. Off, the frame stays in the
        /// camera's own primaries, which are no colour space: any policy but
        /// `ColorPolicy::Assign` (the caller stating what to call it) is
        /// refused by `raw.calibrate`. Independent of `white_balance`: the
        /// matrix is the one for white-balanced samples either way.
        /// Refused by `raw.calibrate` for a camera with no matrix.
        calibrate: bool,
        /// Apply the sRGB transfer curve. Off leaves the output in linear light,
        /// which is the better input to a colour-managed conversion.
        srgb_gamma: bool,
        /// How much of the sensor area is rendered.
        crop: DngCrop,
        /// One output pixel per photosite, or one per colour filter array
        /// cell ([`RawResolution`]). `Cell` replaces the demosaic, so it
        /// needs `demosaic: true` (refused by `raw.resolution` otherwise).
        resolution: RawResolution,
        /// Where the camera's colour comes from, for `calibrate`
        /// ([`CameraColour`]). A camera without a recorded white takes
        /// its warmest calibration's temperature and stands the camera's
        /// `(1, 1, 1)` for its neutral.
        colour: CameraColour,
        /// What a DNG's OpcodeList1 and OpcodeList2 do ([`DngOpcodes`]).
        /// A camera format has no opcode lists and ignores it.
        dng_opcodes: DngOpcodes,
    },
    /// Use the full-size JPEG the camera embedded in the file. Fast, and matches
    /// what the camera's own screen showed, but its resolution and quality are
    /// whatever the camera chose.
    EmbeddedPreview,
    /// PIXL's own develop: scene-linear light, unclamped, in `f32`.
    ///
    /// LibRaw decodes the file (the mosaic, its levels, its colour filter
    /// array, the camera's matrix); everything after the decode is PIXL's,
    /// in this order:
    ///
    /// 1. **Scale**: `(v − black) / (white − black)` per photosite position
    ///    (the black level over its own repeat, any size; the white level one
    ///    value or one per position), negatives kept — read noise below the
    ///    black level stays below 0 rather than being folded up.
    /// 2. **White balance** on the mosaic, as per-colour multipliers
    ///    normalised so the smallest is 1 — so `1.0` is where the *first*
    ///    channel clips in a neutral highlight, and the others clip higher.
    /// 3. **Highlights** ([`Highlights`]): what happens to photosites at clip.
    /// 4. **Demosaic** over the active area (the whole sensor for
    ///    `DngCrop::None`), `f32` in and out, unclamped, on the request's
    ///    threads: Lin's PPG for a Bayer sensor (any phase), Markesteijn's
    ///    one-pass for Fuji's X-Trans (`crate::demosaic`); then the crop.
    /// 5. **Camera → the working space, linear PixlRGB**: the camera's colour (`colour`,
    ///    [`CameraProfile`] states the maths), interpolated between its
    ///    calibration illuminants by the white's correlated colour
    ///    temperature (inverse-CCT weights, as the DNG specification does),
    ///    by the forward matrices where the profile has them and the colour
    ///    matrices otherwise — so a white-balanced neutral lands exactly on
    ///    D65 white either way.
    /// 6. **Noise reduction** (`denoise`), in that linear light, with
    ///    PixlRGB's luminance weights.
    ///
    /// With `mosaic_denoise`, a RAW denoiser runs on the Bayer mosaic
    /// between steps 1 and 2 (after the scale, before the white balance),
    /// and every later step reads its answer. Both it and `denoise` may be
    /// set: they are different stages, the mosaic one first.
    ///
    /// The frame is [`Depth::F32`] linear PixlRGB, described by PIXL's own
    /// ICC profile (no CICP code names it), `1.0` = sensor clip of the white
    /// balance's weakest channel. Nothing is clamped: a highlight the
    /// reconstruction rebuilt stays above 1.0, and every colour the camera
    /// recorded is positive, for a grade to work with. Name `pixel.depth` for any sink but a float TIFF. `ConvertReport::raw`
    /// states the white, the matrices and their weights, the multipliers,
    /// the demosaic and what the highlight step did.
    ///
    /// Refused by `raw`: a four-colour or monochrome sensor, a file with no
    /// colour matrix, data that is not a colour filter array; `Unsupported`:
    /// a red-green-blue filter array that is neither Bayer nor X-Trans.
    Scene {
        /// The white the frame is balanced for.
        white_balance: RawWhiteBalance,
        /// What happens to photosites at sensor clip.
        highlights: Highlights,
        /// How much of the sensor area is rendered.
        crop: DngCrop,
        /// The wavelet noise reduction a grade's `GradeOp::Denoise` runs,
        /// here on the scene-linear frame straight after the demosaic (and
        /// after it is turned upright). `None` reduces nothing.
        denoise: Option<crate::color::grade::Denoise>,
        /// One output pixel per photosite (the demosaic), or one per colour
        /// filter array cell ([`RawResolution`]).
        resolution: RawResolution,
        /// Where the camera's colour comes from ([`CameraColour`]).
        colour: CameraColour,
        /// What a DNG's OpcodeList1 and OpcodeList2 do ([`DngOpcodes`]).
        /// A camera format has no opcode lists and ignores it.
        dng_opcodes: DngOpcodes,
        /// A RAW denoiser on the Bayer mosaic, after the scale and before
        /// the white balance ([`crate::raw::mosaic_denoise`]); `None` runs
        /// none. Refused by `raw.mosaic_denoise` for a mosaic that is not
        /// Bayer. An ONNX model needs the `enhance` feature.
        mosaic_denoise: Option<crate::raw::mosaic_denoise::MosaicDenoise>,
        /// Step 4's demosaic ([`crate::raw::demosaic_model`]): `Classic`
        /// (PPG, Markesteijn), or a learned one (`Model`, demosaicnet),
        /// which needs `resolution: Full` (refused by `raw.demosaic`), a
        /// model made for the file's filter (`raw.demosaic.cfa`; probe's
        /// `raw_cfa` says which), and an ONNX model the `enhance` feature. Under `Model`
        /// a pixel whose neighbourhood (3 × 3 photosites Bayer, 7 × 7
        /// X-Trans) holds a sample at clip after the highlight step takes
        /// the classic demosaic's value, a fixed rule the report counts.
        demosaic: crate::raw::demosaic_model::SceneDemosaic,
    },
}

/// What a develop does with a DNG's opcode lists (Pass 60; DNG 1.7.1
/// chapter 7), each list on its own. No default: Playroom applies both,
/// with a toggle for experts. OpcodeList3 (lens corrections after the
/// demosaic) is never run here: `SourceInfo::dng` states its opcodes for
/// the caller to pass as `ConvertRequest::lens`.
///
/// Where each list runs, as the specification places it:
/// - **OpcodeList1** on the raw image as stored (its whole stored area,
///   masked borders included), before the LinearizationTable. Integer
///   samples stay integers: each opcode works on `v` in code values and its
///   result is rounded once and clipped to `0..=65535`; floating-point
///   samples are clipped to `0..=1`.
/// - **OpcodeList2** on linear reference values, `(v − black) / (white −
///   black)` over the active area, as `f32`. Each result is clipped at 1
///   (sensor clip, where the highlight steps look for it) and not below
///   0: Scene keeps read noise below the black level, and the DNG SDK's
///   GainMap and Scale opcodes clip only the top too. A value map (MapTable,
///   MapPolynomial) is a function of `0..=1` and clips both ways, as it did
///   before this field existed.
///
/// Every opcode's maths, its area, planes and pitch, and how
/// `ConvertReport::dng_opcodes` reports it are on [`OpcodeUse::Apply`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DngOpcodes {
    /// Whether OpcodeList1, on the stored raw image, runs.
    pub list1: OpcodeUse,
    /// Whether OpcodeList2, on linear reference values, runs.
    pub list2: OpcodeUse,
}

impl DngOpcodes {
    /// Both lists applied: what Adobe's readers do, and Playroom's default.
    pub const APPLY: DngOpcodes = DngOpcodes {
        list1: OpcodeUse::Apply,
        list2: OpcodeUse::Apply,
    };
    /// Both lists skipped but for their value maps.
    pub const SKIP: DngOpcodes = DngOpcodes {
        list1: OpcodeUse::Skip,
        list2: OpcodeUse::Skip,
    };
}

/// Whether one of a DNG's opcode lists runs ([`DngOpcodes`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum OpcodeUse {
    /// Run the list, opcode by opcode in its order. PIXL runs:
    /// - **FixBadPixelsConstant (4)**: on a Bayer frame, every photosite
    ///   holding `Constant` becomes the rounded mean of its same-colour
    ///   neighbours that do not: a green's four diagonal neighbours, a red's
    ///   or blue's four two photosites away along the rows and columns
    ///   (neighbours outside the image left out). `BayerPhase` names the
    ///   colour of the image's top-left photosite. A photosite with no such
    ///   neighbour keeps its value, and the line counts it.
    /// - **FixBadPixelsList (5)**: on a Bayer frame, each listed point is
    ///   the rounded mean of the first ring of same-colour neighbours that
    ///   holds a good one (a green's diagonals, then the four two away along
    ///   the axes, then the four two away diagonally; a red's or blue's
    ///   four two away along the axes, then two away diagonally); a pixel
    ///   of a listed rectangle is interpolated across the rectangle, from
    ///   the nearest good same-colour photosite each side along whichever
    ///   axis spans the fewer photosites, weighted by distance. Good means
    ///   inside the image and in no listed point or rectangle; every value
    ///   is read from the frame before the opcode, so the order of the list
    ///   changes nothing.
    /// - **TrimBounds (6)**: the image is trimmed to the rectangle: the
    ///   develop's area and default crop shrink to it, and a later opcode
    ///   of the list sees the trimmed image.
    /// - **MapTable (7)** and **MapPolynomial (8)**: the value maps (they
    ///   also run under `Skip`).
    /// - **GainMap (9)**: each affected sample times the map's gain at its
    ///   centre: row `r` (from the image's top) sits at
    ///   `((r + ½)/height − MapOriginV)/MapSpacingV` in the map's points,
    ///   columns alike, interpolated bilinearly, the edge points carried
    ///   past the map. Height and width are the image's, not the opcode's
    ///   area. A plane past the map's planes takes its last (the DNG SDK's
    ///   reading, by plane index).
    /// - **DeltaPerRow/Column (10, 11)**: `v + Δ`. For an integer DNG, Δ is
    ///   in code values in OpcodeList1 and in 1/65 535 of the range in
    ///   OpcodeList2 (the DNG SDK's 16-bit stage 2); for a floating-point
    ///   one, in the samples' own units in both.
    /// - **ScalePerRow/Column (12, 13)**: `v × s`.
    ///
    /// Each acts on its area (Top, Left, Bottom, Right in the list's image:
    /// the stored image for OpcodeList1, the active area for OpcodeList2),
    /// its planes and every RowPitch-th row and ColPitch-th column from the
    /// area's corner.
    ///
    /// Any other opcode, and one stating a DNG version past 1.7.1, is
    /// refused by `raw.dng_opcodes.list1` (or `list2`), naming it — unless
    /// the file marks it optional, when it is skipped and reported. The
    /// "preview quality" flag is reported and ignored: PIXL renders at full
    /// quality. The bad-pixel opcodes on a frame that is not Bayer are
    /// refused the same way.
    Apply,
    /// Run only the list's value maps, which say what the stored values
    /// mean (an Adobe lossy DNG is not linear without its MapPolynomial).
    /// Every other opcode is skipped and reported.
    Skip,
}

/// One opcode of a DNG's OpcodeList1 or OpcodeList2, and what the develop
/// did with it ([`DngOpcodes`]).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DngOpcodeLine {
    /// 1 or 2; 3 in [`crate::dng_lens_correction`]'s lines, where `ran`
    /// says the suggestion carries it.
    pub list: u8,
    /// Its place in the list, from 0.
    pub index: u32,
    /// The opcode's number in the DNG specification.
    pub id: u32,
    /// The specification's name, `"GainMap"`, or `"opcode 99"`.
    pub name: String,
    /// The file's flags: the opcode may be left out, and a preview may skip
    /// it.
    pub optional: bool,
    /// The file's flag that a preview may skip it; PIXL reports it and
    /// ignores it.
    pub preview_may_skip: bool,
    /// Whether the develop ran it.
    pub ran: bool,
    /// What it did (`"gains 1.004..4.683 over 3 145 728 samples"`), or why
    /// it did not run.
    pub detail: String,
    /// The rectangle it acts on, `[top, left, bottom, right]`, in its
    /// list's image; `None` for an opcode with none.
    pub area: Option<[u32; 4]>,
}

/// How many pixels a RAW develop makes. No default: a preview's choice.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum RawResolution {
    /// One pixel per photosite: the demosaic fills every colour at every
    /// photosite.
    Full,
    /// One pixel per cell of the colour filter array, each colour the mean
    /// of its photosites in the cell: no interpolation. The cell is the
    /// smallest square dividing the filter array's tile that, placed on the
    /// tile, gives every cell every colour — the first such placement (row
    /// by row) where every cell holds each colour equally often: 2 × 2 for
    /// Bayer and a four-colour 2 × 2 tile (half the width and height), 3 × 3
    /// for X-Trans (a third; 2 red, 5 green, 2 blue in every cell). A frame
    /// with no colour filter array (monochrome, linear) takes the mean of
    /// each 2 × 2 from the stored image's corner. The frame is the cells
    /// wholly inside the active area (and inside the default crop, with
    /// `DngCrop::Best`). A cell's colours sit at their photosites' centroids,
    /// not its centre: a fraction of a pixel of colour misregistration on
    /// fine detail.
    ///
    /// For previews that need the RAW's range. Measured on a 102 MP Bayer
    /// file (8 threads): Scene 4.9 s / 1.49 GB at full size, 3.4 s / 0.51 GB
    /// here — the decode is LibRaw's either way. Develop with `demosaic:
    /// false` is refused (`raw.resolution`): a cell is the demosaic's
    /// alternative.
    Cell,
    /// One pixel per `factor × factor` block of photosites (Pass 106), each
    /// colour the mean of its photosites in the block: [`Self::Cell`]'s
    /// means over a block of whole cells, on the cell's grid, so every block
    /// holds each colour equally often. `factor` is a multiple of the cell's
    /// side (2 for Bayer, a four-colour 2 × 2 tile or no colour filter
    /// array; 3 for X-Trans) and at most 64; anything else is refused by
    /// `raw.resolution.factor`. `Binned { factor }` at the cell's side is
    /// `Cell`, bit for bit. The frame is the blocks wholly inside the active
    /// area (and the default crop, with `DngCrop::Best`).
    ///
    /// For proxies and thumbnails smaller than a cell gives: on a 24 MP Bayer
    /// body `Cell` is 3000 × 2000 and factor 4 is 1500 × 1000, so a 2560 px
    /// proxy is `Cell` then a resize there; on 61 and 102 MP bodies factor 4
    /// is 2388 and 2904 px. Develop with `demosaic: false` is refused
    /// (`raw.resolution`), as for `Cell`.
    Binned {
        /// Photosites per block side: a whole number of cells, `≤ 64`.
        factor: u32,
    },
}

impl RawResolution {
    /// The largest `Binned` factor.
    pub const MAX_FACTOR: u32 = 64;

    /// The factor's own bounds, before a byte is read (whether it is a
    /// whole number of cells needs the sensor).
    pub(crate) fn check(self) -> Result<(), PixlError> {
        match self {
            RawResolution::Binned { factor } if factor == 0 || factor > Self::MAX_FACTOR => {
                Err(PixlError::invalid(
                    "raw.resolution.factor",
                    format!(
                        "{factor} photosites a side: a block is 1 to {} photosites a side, a whole number of the sensor's cells",
                        Self::MAX_FACTOR
                    ),
                ))
            }
            _ => Ok(()),
        }
    }
}

/// The white a [`RawMode::Scene`] develop balances for.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum RawWhiteBalance {
    /// The camera's own, from the multipliers it recorded (`wb_coeffs`, a
    /// DNG's `AsShotNeutral`). Refused by `raw.white_balance` when the file
    /// records none.
    AsShot,
    /// A white the caller names, in the model the `WhiteBalance` grade op and
    /// `SourceInfo::as_shot_white` use: the camera's response to that white
    /// through the interpolated matrix becomes its neutral. The as-shot white
    /// `probe` reports, stated here, develops as `AsShot` does.
    Stated {
        /// `1667.0..=25000.0`.
        temperature_kelvin: f32,
        /// `-0.1..=0.1` in `Δuv`.
        tint: f32,
    },
}

/// What a [`RawMode::Scene`] develop does with photosites at sensor clip,
/// after the white balance, where channel `c` clips at its multiplier `m_c`
/// (`≥ 1`). Named, with no default: every one of these is a look.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Highlights {
    /// Every photosite clamped at 1.0 (and every demosaiced sample again,
    /// since the interpolation can overshoot): a blown highlight is neutral
    /// white and nothing is above 1.0 in the camera's space. dcraw `-H 0`.
    Clip,
    /// Nothing done: the white-balanced values as they are, up to each
    /// channel's `m_c`. Keeps the most headroom, and turns a highlight
    /// magenta where green clipped and red and blue did not. dcraw `-H 1`.
    Unclipped,
    /// dcraw's `blend_highlights` (`-H 2`), after the demosaic, at every
    /// pixel with a channel above 1.0: the pixel is taken unclipped and
    /// clipped at 1.0 into dcraw's luminance/chroma space
    /// (`L = r + g + b`, `C₁ = √3 (r − g)`, `C₂ = 2b − r − g`); the unclipped
    /// luminance is kept and its chroma scaled to the clipped one's
    /// magnitude. Highlights fade to white and keep their brightness above
    /// 1.0.
    Blend,
    /// darktable 4.4's "inpaint opposed", on the white-balanced mosaic. A
    /// photosite is clipped at 0.987 of sensor clip. Every photosite's
    /// reference is `opp = ((∛μ_a + ∛μ_b) / 2)³`, `μ_a`, `μ_b` the means of the
    /// *other two* colours over its 3×3 neighbourhood; a colour's chrominance
    /// `C_c` is the mean of `v − opp` over its unclipped photosites (above 3%
    /// of clip) within two photosites of a clipped one, summed in `f64`; and a
    /// clipped photosite becomes `max(v, opp + C_c)`. Rebuilds a clipped
    /// channel from the ones that did not clip, above 1.0 where they say so.
    InpaintOpposed,
    /// Pass 107a: a clipped channel rebuilt from the colour around it, carried
    /// in from any distance by a coarse-to-fine fill (lightcraft study #5,
    /// reimplemented), with weights read from the neighbourhood so that no
    /// pixel's own noise switches it on or off.
    ///
    /// A first pass over the whole mosaic (white-balanced, no demosaic) cuts
    /// it into 6 × 6 photosite blocks on the cell grid. Per block and colour
    /// `c`: the clip weight `C_c`, the mean over its photosites of
    /// `smoothstep(0.90, 0.987, v)` on the sensor's values (0.987 is
    /// `InpaintOpposed`'s clip); the mean `q_c` of the white-balanced values,
    /// each weighted by one minus its own smoothstep; the block's chromaticity
    /// `q / Σq`, trusted with weight `W = 1 − max_c C_c` (0 where `Σq` is
    /// under 3% of clip). A pyramid of `W`-weighted 2 × 2 means fills it, each
    /// level `W·own + (1 − W)·(the coarser level, bilinear)`.
    ///
    /// Then, after the demosaic, at every pixel `p` (white-balanced camera
    /// RGB), with `w` the `C` and `r` the filled chromaticity sampled
    /// bilinearly at the pixel's centre, `r` drawn toward neutral by
    /// `min_c w_c` (no colour is known where every channel clipped):
    ///
    /// ```text
    /// a_k   = 1 − w_k + 10⁻³
    /// S     = max(Σ a_k p_k / Σ a_k r_k,  max_c w_c p_c / r_c)
    /// out_c = p_c + w_c max(0, S r_c − p_c)     = (1 − w_c) p_c + w_c max(p_c, S r_c)
    /// ```
    ///
    /// Continuous and monotone in every channel, it never lowers one, and
    /// leaves `p` exactly where no block nearby comes within 0.90 of clip.
    /// The blocks sit on the frame's cell grid, so a region is the full
    /// render, cut.
    Diffused,
}

/// Where a RAW develop's camera colour comes from: the matrices that take
/// the camera's white-balanced response into XYZ, and through which the
/// camera's as-shot neutral names its white. No default: which camera
/// colour a render has is the caller's choice.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum CameraColour {
    /// The file's own. A camera format's is LibRaw's table: one matrix per
    /// camera, at D65 (Adobe's). A DNG's is its own tags, DNG 1.7.1
    /// chapter 6: ColorMatrix 1–3 with their calibration illuminants,
    /// CameraCalibration where the file's two calibration signatures
    /// match, AnalogBalance, and ForwardMatrix 1–3 where every colour
    /// matrix has one. `SourceInfo::camera_profile` is this profile, in the
    /// terms [`CameraProfile`] states.
    Container,
    /// The caller's profile, in place of everything the file says about
    /// its colour but its as-shot neutral (the camera's white-balance
    /// multipliers, which `RawWhiteBalance::AsShot` still reads). The file's
    /// own profile, read off `SourceInfo::camera_profile` and stated here,
    /// develops as `Container` does, byte for byte. Three-colour sensors
    /// only (a four-colour sensor is refused by `raw.colour`); on a
    /// monochrome sensor there is no colour for it to act on.
    Stated(CameraProfile),
    /// PIXL's own, from the named version of PIXL's camera database: the
    /// camera's A and D65 calibrations (and, for some, a third under
    /// fluorescent and LED light), fitted by PIXL from the camera's measured
    /// spectral sensitivities, in place of everything the file says about its
    /// colour but its as-shot neutral and a DNG's AnalogBalance (how its
    /// samples were stored). The camera is found by its names, exactly: a
    /// camera format's LibRaw identification, a DNG's own Make and Model
    /// (`SourceInfo::camera_colour` says which versions hold it). A camera
    /// the version does not hold is refused by `raw.colour`, naming it; it is
    /// never developed with another colour in its place. A version this
    /// engine does not have is refused by `raw.colour.version`.
    Pixl {
        /// A version of PIXL's camera database that this engine holds.
        version: u32,
    },
    /// A DNG camera profile (`.dcp`, E21), read by `read_camera_profile`
    /// and stated whole: its matrices as `Stated` takes them (with the
    /// file's own AnalogBalance), and its HueSatMap, LookTable and tone
    /// curve where [`crate::raw::dcp::DcpProfile`] says. Three-colour
    /// sensors only (refused by `raw.colour`). Its tables and tone curve
    /// are `RawMode::Scene`'s; a profile with only matrices develops under
    /// either mode.
    Dcp(Box<crate::raw::dcp::DcpProfile>),
}

/// A camera's colour in DNG's terms (DNG 1.7.1, chapter 6), for a
/// three-colour camera: one to three calibrations under named lights, and
/// the analog balance.
///
/// **How a develop uses it** (`RawMode::Scene`, `RawMode::Develop`'s
/// `calibrate`, `SourceInfo::as_shot_white`):
/// - Each calibration's XYZ → camera matrix is `AB · CC · CM` (the analog
///   balance as a diagonal, the camera calibration, the colour matrix).
///   The white the camera's neutral names is found through these, weighted
///   at the white's own temperature: the two calibrations whose
///   temperatures bracket it (with three, the pair either side of the
///   middle one), linearly in inverse temperature, all on the nearer one
///   outside them; the temperature is iterated from the warmest
///   calibration's until it moves less than 0.01 K, as the DNG SDK does.
/// - **The forward-matrix path**, the specification's preferred one, when
///   every calibration has a forward matrix: each forward matrix is first
///   scaled row by row so that the camera's `(1, 1, 1)` lands on D50 (xy
///   0.3457, 0.3585, the PCS white), then the forward matrices and the
///   camera calibrations are weighted as above. With the camera's neutral
///   `n`, `ABCC = AB · CC` and `r = ABCC⁻¹ · n`, the white-balanced camera
///   → XYZ D50 is `FM · diag(1/r) · ABCC⁻¹ · diag(n)` — exactly the
///   specification's `FM · D · (AB · CC)⁻¹` on the unbalanced camera,
///   applied to the balanced one and scaled so that a balanced neutral
///   `(1, 1, 1)` has `Y = 1`. Then Bradford from D50 to D65 and into the
///   output's primaries.
/// - **The colour-matrix path** otherwise: each row of
///   `(AB · CC · CM)(T) · RGB→XYZ` normalised to sum to 1 (so a balanced
///   neutral is the output's D65 white) and inverted.
/// - Either way a balanced neutral comes out white with `Y = 1`; the paths
///   differ in the colours, where the forward matrices were fitted for.
///   `RawReport::colour_path` names the one taken.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CameraProfile {
    /// One to three, in any order (they are taken by temperature), no two
    /// at one temperature (`raw.colour.illuminants[i].light`). Every one
    /// has a forward matrix or none does
    /// (`raw.colour.illuminants[i].forward_matrix`).
    pub illuminants: Vec<ProfileIlluminant>,
    /// DNG's AnalogBalance: the gain the camera applied per colour before
    /// its samples were stored. Positive; `None` is `(1, 1, 1)`.
    pub analog_balance: Option<[f64; 3]>,
}

/// One calibration of a [`CameraProfile`]. Matrices are row-major, rows
/// first: `color_matrix[r][c]` is row `r`, column `c`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ProfileIlluminant {
    /// The light the matrices were fitted under (DNG's
    /// CalibrationIlluminant, or IlluminantData's chromaticity).
    pub light: ProfileLight,
    /// DNG's ColorMatrix: XYZ → the reference camera's space, at this
    /// light. Invertible.
    pub color_matrix: [[f64; 3]; 3],
    /// DNG's CameraCalibration: the reference camera's space → this
    /// camera's (`None` is the identity). Invertible. A DNG's own takes
    /// part only where its CameraCalibrationSignature equals its
    /// ProfileCalibrationSignature; a stated one always does.
    pub camera_calibration: Option<[[f64; 3]; 3]>,
    /// DNG's ForwardMatrix: the white-balanced reference camera → XYZ D50.
    /// Only its proportions within each row count (each row is scaled so
    /// that `(1, 1, 1)` lands on D50); every row must sum to a positive
    /// number.
    pub forward_matrix: Option<[[f64; 3]; 3]>,
}

/// The light a calibration was fitted under. The names are EXIF's
/// LightSource (and DNG's CalibrationIlluminant) values, each standing at
/// the temperature the DNG SDK assigns it (`A` 2850 K, `D50` 5000 K,
/// `D65` 6500 K, `IsoStudioTungsten` 3200 K …).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ProfileLight {
    /// No light stated: allowed only for a profile's one calibration,
    /// which then stands at 6500 K (as a DNG's lone unknown one does).
    Unknown,
    /// EXIF Daylight, 5500 K.
    Daylight,
    /// EXIF Fluorescent, 4150 K.
    Fluorescent,
    /// EXIF Tungsten (incandescent), 2850 K.
    Tungsten,
    /// EXIF Flash, 5500 K.
    Flash,
    /// EXIF fine weather, 5500 K.
    FineWeather,
    /// EXIF cloudy weather, 6500 K.
    CloudyWeather,
    /// EXIF shade, 7500 K.
    Shade,
    /// EXIF daylight fluorescent (5700–7100 K), taken as 6400 K.
    DaylightFluorescent,
    /// EXIF day white fluorescent (4600–5500 K), taken as 5050 K.
    DaylightWhiteFluorescent,
    /// EXIF cool white fluorescent (3800–4500 K), taken as 4150 K.
    CoolWhiteFluorescent,
    /// EXIF white fluorescent (3250–3800 K), taken as 3525 K.
    WhiteFluorescent,
    /// EXIF warm white fluorescent (2600–3250 K), taken as 2925 K.
    WarmWhiteFluorescent,
    /// CIE illuminant A, 2850 K.
    A,
    /// CIE illuminant B, 5500 K.
    B,
    /// CIE illuminant C, 6500 K.
    C,
    /// CIE D55, 5500 K.
    D55,
    /// CIE D65, 6500 K.
    D65,
    /// CIE D75, 7500 K.
    D75,
    /// CIE D50, 5000 K.
    D50,
    /// ISO studio tungsten, 3200 K.
    IsoStudioTungsten,
    /// DNG 1.6's IlluminantData: a light by its CIE 1931 chromaticity, at
    /// the temperature that white names (`x, y > 0`, `x + y < 1`).
    Chromaticity {
        /// CIE 1931 `x`, above 0.
        x: f64,
        /// CIE 1931 `y`, above 0, with `x + y` below 1.
        y: f64,
    },
}

/// JPEG chroma subsampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Subsampling {
    /// 4:4:4 — no chroma subsampling.
    Yuv444,
    /// 4:2:2
    Yuv422,
    /// 4:2:0
    Yuv420,
    /// Greyscale — chroma discarded.
    Grey,
}

/// What aom's rate-distortion search optimises (`tune`). It decides which
/// details the bits go to, so two tunings at one `quality` are different
/// pictures of different sizes. libheif's own choice, when nothing is said,
/// is `Ssim`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum AvifTune {
    /// Peak signal-to-noise ratio.
    Psnr,
    /// Structural similarity.
    Ssim,
    /// aom's still-image tuning ("image quality", aom 3.12 and later). An
    /// encoder built without it is `EncoderUnavailable`, naming the field.
    /// Refused with `lossless` (`encode.tune`): it turns on aom's chroma
    /// delta quantisation, which aom will not combine with lossless coding.
    Iq,
}

impl AvifTune {
    pub(crate) fn as_param(self) -> &'static str {
        match self {
            AvifTune::Psnr => "psnr",
            AvifTune::Ssim => "ssim",
            AvifTune::Iq => "iq",
        }
    }
}

/// The most pixels one AV1 coded image may hold in a file PIXL writes:
/// 16384 × 16384, the largest image libavif (and what is built on it)
/// decodes by default.
pub const AVIF_SINGLE_MAX_PIXELS: u64 = 16384 * 16384;

/// The longest side of one AV1 coded image in a file PIXL writes: libavif's
/// default dimension limit.
pub const AVIF_SINGLE_MAX_SIDE: u32 = 32768;

/// The largest `AvifTiling::Grid::tile`: a tile is a coded image, so a
/// square one is held to [`AVIF_SINGLE_MAX_PIXELS`].
pub const AVIF_TILE_MAX: u32 = 16384;

/// The most columns, and rows, a HEIF grid holds: it stores each count less
/// one in a byte.
pub const AVIF_GRID_MAX_COUNT: u32 = 256;

/// How an AVIF's picture is laid out in coded images.
///
/// An AV1 still is one frame, and a decoder has to hold all of it. Past a
/// size (see [`AVIF_SINGLE_MAX_PIXELS`]) `Single` is refused by
/// `encode.tiling` rather than written for readers that will not open it:
/// name a grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum AvifTiling {
    /// One coded image.
    Single,
    /// A HEIF `grid` item over square tiles of `tile × tile` pixels, each an
    /// AV1 still of its own:
    ///
    /// - `⌈W / tile⌉` columns and `⌈H / tile⌉` rows, at most 256 of each
    ///   (the grid stores each count in a byte);
    /// - every tile is the same size, as HEIF requires. The last column and
    ///   row are filled out by repeating the picture's edge pixel, and the
    ///   grid item's own size crops that away on decode;
    /// - `tile` is 64–[`AVIF_TILE_MAX`], and even when chroma is subsampled;
    ///   with subsampled chroma the picture's width must be even too (and
    ///   its height at 4:2:0), as MIAF requires of a grid;
    /// - tiles are encoded one after another and never see each other, so at
    ///   low quality a tile's edge can show as a seam, and the file is a
    ///   little larger than the single image;
    /// - three channels only: libheif writes a tile's alpha as an auxiliary
    ///   image of the tile, which other readers do not look for. No gain map.
    ///
    /// The peak memory is one tile's encode above the frame, whatever the
    /// frame's size: measured on a 102 MP frame at 4:4:4, 3.9 GB as one
    /// image, 1.2 GB in tiles of 4096 and 0.8 GB in tiles of 2048.
    ///
    /// **Many small tiles cost the reader.** libheif 1.21 keeps a decoder
    /// per tile, each with a thread per core: the 96 tiles of a 24 MP
    /// picture at 512 are 2 688 threads on 28 cores, past a container's
    /// usual limit, and that reader then fails (PIXL's own read says so;
    /// libheif's default returns the missing tiles green). libavif and
    /// libheif 1.23 read the same file whole. Tiles of 2048 or more keep
    /// the count low and cost almost nothing in size.
    Grid {
        /// The side of each square tile in pixels, 64 to `AVIF_TILE_MAX`;
        /// refused by `encode.tiling.tile`.
        tile: u32,
    },
}

/// Chroma sampling for the HEIF-family encoders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Chroma {
    /// 4:2:0 — smallest, and what most HEIC/AVIF files use.
    Yuv420,
    /// 4:2:2
    Yuv422,
    /// 4:4:4 — full chroma resolution. Required for lossless.
    Yuv444,
}

impl Chroma {
    pub(crate) fn as_param(self) -> &'static str {
        match self {
            Chroma::Yuv420 => "420",
            Chroma::Yuv422 => "422",
            Chroma::Yuv444 => "444",
        }
    }
}

/// The matrix a HEIF-family sink converts RGB to Y/Cb/Cr with before the
/// codec sees it — ITU-T H.273 Table 4 — written into the file's `nclx` box so
/// a decoder converts back with the same one. Named by the caller: it changes
/// the pixels a lossy codec keeps, and there is no default.
///
/// The conversion is libheif's, full range. The `nclx` box always states the
/// matrix; its primaries and transfer are the output's CICP, or
/// "unspecified" (2) where an ICC profile describes the colour, which is then
/// written beside it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum YCbCrMatrix {
    /// BT.601 (code 6): what libheif used whenever nothing was said, and what
    /// every HEIF reader assumes when a file states no matrix.
    Bt601,
    /// BT.709 (code 1): the matrix for BT.709/sRGB primaries.
    Bt709,
    /// BT.2020 non-constant luminance (code 9): the matrix for Rec.2020 and
    /// Rec.2100 primaries, sparing wide-gamut chroma a BT.601 round trip.
    Bt2020Ncl,
    /// Identity / GBR (code 0): no matrix at all — the codec's three planes
    /// hold G, B and R. Needs `Chroma::Yuv444` (a subsampled plane would be a
    /// subsampled primary). With `lossless` it is the one lossless HEIF of the
    /// decoded pixels: nothing is converted, so the round trip is exact.
    Identity,
}

impl YCbCrMatrix {
    /// The H.273 code point.
    pub fn code(self) -> u8 {
        match self {
            YCbCrMatrix::Bt601 => 6,
            YCbCrMatrix::Bt709 => 1,
            YCbCrMatrix::Bt2020Ncl => 9,
            YCbCrMatrix::Identity => 0,
        }
    }

    /// The matrix an H.273 code point names, where it is one of these. BT.601
    /// is two code points (5, the 625-line wording, and 6); both are the same
    /// coefficients.
    pub fn from_code(code: u8) -> Option<YCbCrMatrix> {
        Some(match code {
            0 => YCbCrMatrix::Identity,
            1 => YCbCrMatrix::Bt709,
            5 | 6 => YCbCrMatrix::Bt601,
            9 => YCbCrMatrix::Bt2020Ncl,
            _ => return None,
        })
    }
}

/// PNG deflate effort.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PngCompression {
    /// The quickest deflate, largest file.
    Fast,
    /// The middle setting between speed and size.
    Balanced,
    /// The smallest file, slowest.
    Best,
}

/// PNG scanline filter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PngFilter {
    /// PNG filter type None.
    NoFilter,
    /// PNG filter type Sub: the difference from the pixel to the left.
    Sub,
    /// PNG filter type Up: the difference from the pixel above.
    Up,
    /// PNG filter type Average: the difference from the mean of left and
    /// above.
    Average,
    /// PNG filter type Paeth.
    Paeth,
    /// The filter chosen scanline by scanline.
    Adaptive,
}

/// TIFF pixel compression. All three are lossless.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TiffCompression {
    /// No compression. Largest, fastest, most compatible.
    None,
    /// LZW — universally supported, modest ratio.
    Lzw,
    /// Deflate — better ratio than LZW, slightly less universal.
    Deflate,
}

/// DNG pixel compression.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum DngCompression {
    /// Samples stored as they are.
    Uncompressed,
    /// Lossless JPEG-92 — what Adobe's converter and DNGLab emit.
    Lossless,
    /// Lossless JPEG XL (DNG 1.7, Compression 52546): each 256 × 256 tile a
    /// one-channel (or three-channel LinearRaw) 16-bit modular codestream,
    /// bit-exact. `effort` is libjxl's, 2–9 (its effort-1 lossless encoder
    /// corrupts memory on one 16-bit channel). `interleave` is the stored
    /// image's RowInterleaveFactor and ColumnInterleaveFactor: 1 stores the
    /// mosaic as it lies; the colour filter array's repeat (2 for Bayer, 6
    /// for X-Trans) stores every colour plane together, which is what
    /// makes JPEG XL compress a mosaic well. PIXL lays the fields out as
    /// the whole stored image split into fields (the DNG SDK's
    /// row-interleaved image); that layout has not yet been checked against
    /// an Adobe-written JPEG XL DNG, so 1 is the one layout stated as safe
    /// for other readers. Integer frames only; the file states
    /// DNGBackwardVersion 1.7, so an older reader refuses it, and LibRaw
    /// does not read it (PIXL's own DNG reader does). `Encode::Dng`'s
    /// predictor is unused here, still held to 1–7 as under `Uncompressed`.
    JxlLossless {
        /// libjxl's effort, 2–9.
        effort: u8,
        /// The row and column interleave factor: 1, or the filter array's
        /// repeat.
        interleave: u8,
    },
}

/// How [`Encode::LinearDng`] stores its samples. Every one is lossless.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum LinearDngCompression {
    /// 16-bit integers or 32-bit floats as they are.
    Uncompressed,
    /// Lossless JPEG with `predictor` (1–7), three components: 16-bit only.
    Lossless {
        /// The lossless JPEG predictor, 1–7.
        predictor: u8,
    },
    /// Deflate with the floating-point predictor (TIFF Technical Note 3):
    /// 32-bit floats only.
    Deflate,
}

/// How much of the sensor area ends up in the output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DngCrop {
    /// Keep every sensor pixel, including the masked border.
    None,
    /// The camera's own active area.
    ActiveArea,
    /// The camera's recommended crop.
    Best,
}

/// The encoder and every knob it has. No knob has a default.
///
/// Quality and effort are **different axes** and are named separately throughout:
/// quality (or distance) decides how much detail survives, effort and speed decide
/// only how long the encoder works to reach it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Encode {
    /// JXL VarDCT. `distance` is butteraugli distance: 0.0 = mathematically
    /// lossless, 1.0 = visually lossless, higher = smaller. Range 0.0–25.0.
    JxlLossy {
        /// Butteraugli distance, 0.0–25.0; refused by `encode.distance`
        /// outside it.
        distance: f32,
        /// libjxl's effort, 1–9: higher is slower and usually smaller.
        effort: u8,
        /// The encoder's own threads, 1–1024.
        threads: u32,
    },
    /// JXL Modular, mathematically lossless.
    JxlLossless {
        /// libjxl's effort, 1–9.
        effort: u8,
        /// The encoder's own threads, 1–1024.
        threads: u32,
    },
    /// Bit-exact JPEG-to-JXL repack. Requires `InputFormat::Jpeg`, no resize and
    /// no pixel conversion. The original JPEG can be reconstructed byte-for-byte,
    /// and all of its APPn metadata rides along inside the container.
    JxlJpegRepack {
        /// libjxl's effort, 1–9.
        effort: u8,
        /// The encoder's own threads, 1–1024.
        threads: u32,
    },
    /// Recover the original JPEG from a JXL that was made by the repack above.
    /// Byte-for-byte exact, and only possible when the JXL carries JPEG
    /// reconstruction data — otherwise use `Jpeg` to re-encode the pixels.
    JpegFromJxl,
    /// Baseline JPEG via libjpeg-turbo. 8-bit only.
    Jpeg {
        /// libjpeg quality, 1–100; higher keeps more.
        quality: u8,
        /// How chroma is sampled.
        subsampling: Subsampling,
        /// Optimise Huffman tables — smaller output, slower encode, same pixels.
        optimize: bool,
        /// Write a gain map lifting this SDR base to the HDR master: an
        /// UltraHDR JPEG (MPF, ISO 21496-1 APP2, and `hdrgm` XMP where the
        /// primary has no other XMP). Needs `sdr` over an HDR master.
        gain_map: Option<crate::gainmap::GainMapEncode>,
    },
    /// PNG. Always lossless. 8- or 16-bit, 1–4 channels.
    Png {
        /// How hard deflate works.
        compression: PngCompression,
        /// The scanline filter.
        filter: PngFilter,
    },
    /// AVIF via libheif's AV1 encoder. The one HEIF-family export: HEIC
    /// (HEVC) is read but not written.
    Avif {
        /// Quality, 1–100; higher keeps more.
        quality: u8,
        /// Encode losslessly. The tune must then allow it.
        lossless: bool,
        /// Bits per coded sample: 8, 10 or 12.
        bit_depth: u8,
        /// How chroma is sampled.
        chroma: Chroma,
        /// 0 = slowest and smallest, 9 = fastest. Quality is set by `quality`.
        speed: u8,
        /// How RGB becomes the codec's Y/Cb/Cr, stated in the file's `nclx`.
        matrix: YCbCrMatrix,
        /// Write a gain map lifting this SDR base to the HDR master: an ISO
        /// 21496-1 `tmap` item. Needs `sdr` over an HDR master.
        gain_map: Option<crate::gainmap::GainMapEncode>,
        /// The threads the AV1 encoder itself may use, 1–64. Left unstated,
        /// libheif gives aom every core the machine has. They are the
        /// encoder's own: `ConvertRequest::threads` covers PIXL's stages.
        threads: u32,
        /// What the encoder optimises for. It changes the pixels, so it is
        /// the caller's; see [`AvifTune`].
        tune: AvifTune,
        /// One coded image, or a grid of tiles; see [`AvifTiling`].
        tiling: AvifTiling,
    },
    /// TIFF. Always lossless. 8- or 16-bit, 1–4 channels.
    Tiff {
        /// How the pixel data is compressed.
        compression: TiffCompression,
    },
    /// WebP. 8-bit only, and no dimension may exceed 16383.
    WebP {
        /// Quality, 1–100; higher keeps more.
        quality: u8,
        /// Use WebP's lossless coding.
        lossless: bool,
        /// 0 = fastest, 6 = smallest. Quality is set by `quality`.
        method: u8,
    },
    /// DNG from a RAW source. Requires `InputFormat::Raw`.
    Dng {
        /// How the raw samples are stored.
        compression: DngCompression,
        /// Embed the original RAW file (compressed) inside the DNG.
        embed_original: bool,
        /// Also write a 1024-pixel JPEG preview of the develop.
        preview: bool,
        /// Also write a 256-pixel thumbnail of the develop.
        thumbnail: bool,
        /// How much of the sensor area is stored.
        crop: DngCrop,
        /// Scale black/white levels to the full range of the sample type.
        apply_scaling: bool,
        /// Lossless JPEG predictor, 1–7. 1 is the safe default for Bayer data.
        predictor: u8,
        /// Which image inside the RAW container to convert (0 = primary).
        index: u32,
    },
    /// The rendered frame as a linear DNG (PhotometricInterpretation
    /// LinearRaw), every edit baked in: a frame another raw editor opens
    /// with its own tools, in the conversion's own primaries. Three
    /// channels, `Depth::Sixteen` or `Depth::F32`, and a linear output
    /// description with known primaries (linear sRGB, linear Rec.2020 or
    /// linear Display P3 — CICP transfer 8 with primaries 1, 9 or 12 — or
    /// PIXL's linear PixlRGB profile: `ColorSpaceRef::LinearPixlRgb`, a
    /// Scene frame's, the master's floats), refused by `color`
    /// otherwise. ColorMatrix1 is XYZ → those primaries
    /// at D65 (CalibrationIlluminant1 21), AsShotNeutral 1, 1, 1, and no
    /// profile or tone curve: the renderer's own look applies. A float
    /// frame whose largest value is `m > 1` is stored divided by `2^k`,
    /// `k = ⌈log₂ m⌉` (exact), with BaselineExposure `+k`.
    LinearDng {
        /// How the samples are stored.
        compression: LinearDngCompression,
    },
    /// Raw samples and no container, for a host that hands them straight to a
    /// display surface — a preview frame without a PNG encode and decode.
    /// `Sink::Bytes` only: a file on disk would outlive its colour
    /// description, which nothing but `ConvertReport::pixels` carries (the
    /// ICC profile and/or CICP, and the light level of HDR pixels). The
    /// samples are interleaved, little-endian, rows packed, with the
    /// buffer's channels (1–4, as `pixel.channels` makes them), in the
    /// output's own encoding: PQ pixels are the PQ signal.
    Pixels {
        /// The sample type, which must agree with the buffer's depth.
        sample: PixelSample,
    },
    /// PIXL's master cache (Pass 76): the master after the optics — the
    /// source decoded, its gain map applied, turned upright, through the
    /// enhance chain and the lens — as a lossless float JPEG XL (linear
    /// PixlRGB, the working space, by PIXL's ICC profile; `1.0` = 203 cd/m²,
    /// stated in the file), with a `pixl` box
    /// recording how it was made. Rendered from with
    /// [`InputFormat::MasterCache`], the output is the render from the
    /// original, byte for byte.
    ///
    /// Needs `ColorPolicy::Master` and `MetadataPolicy::preserve_all()`:
    /// the cache keeps every block, and the render's policy chooses.
    /// Everything past the optics is the render's, and refused here by
    /// name: the grade, retouch, framing past its orientation, a region, a
    /// resize, overlays, output sharpening, an inspection, a measurement.
    /// `effort` 1–9 is libjxl's (1 is the fastest and, for these floats,
    /// as small as any); `threads` are its own.
    MasterCache {
        /// libjxl's effort, 1–9.
        effort: u8,
        /// The encoder's own threads, 1–1024.
        threads: u32,
    },
}

/// How a [`Encode::Pixels`] sample is stored. It must agree with the
/// buffer's depth: `U8` with 8-bit, `U16` with 16-bit, `F16` and `F32` with
/// `Depth::F32`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PixelSample {
    /// 8-bit unsigned.
    U8,
    /// 16-bit unsigned.
    U16,
    /// IEEE half precision, rounded to nearest from the f32 buffer (what a
    /// float16 display surface takes); beyond ±65504 a sample becomes ±∞.
    F16,
    /// 32-bit IEEE float, as the buffer holds it.
    F32,
}

impl PixelSample {
    pub(crate) fn bytes(self) -> usize {
        match self {
            PixelSample::U8 => 1,
            PixelSample::U16 | PixelSample::F16 => 2,
            PixelSample::F32 => 4,
        }
    }

    /// The buffer depth this sample is made from.
    pub(crate) fn depth(self) -> Depth {
        match self {
            PixelSample::U8 => Depth::Eight,
            PixelSample::U16 => Depth::Sixteen,
            PixelSample::F16 | PixelSample::F32 => Depth::F32,
        }
    }
}

/// What an encoder will accept. Replaces a pile of ad-hoc checks with one table,
/// so a new encoder cannot silently forget a constraint.
pub(crate) struct Caps {
    pub name: &'static str,
    pub depths: &'static [Depth],
    pub channels: &'static [u8],
    /// Set when the encoder works on the source bytes rather than pixels, and so
    /// only accepts one input format.
    pub requires_input: Option<InputFormat>,
    /// Whether the container can carry a PQ/HLG transfer.
    pub hdr_capable: bool,
    /// Whether the container has a standard place for IPTC-IIM.
    pub writes_iptc: bool,
    pub max_dimension: Option<u32>,
}

const D8: &[Depth] = &[Depth::Eight];
const D8_16: &[Depth] = &[Depth::Eight, Depth::Sixteen];
const D8_16_F32: &[Depth] = &[Depth::Eight, Depth::Sixteen, Depth::F32];
const C_ALL: &[u8] = &[1, 2, 3, 4];
const C_RGB: &[u8] = &[3, 4];
const C_JPEG: &[u8] = &[1, 3];
const C_NONE: &[u8] = &[];
const D16_F32: &[Depth] = &[Depth::Sixteen, Depth::F32];
const D_F32: &[Depth] = &[Depth::F32];
const C_THREE: &[u8] = &[3];

impl Encode {
    pub(crate) fn name(&self) -> &'static str {
        self.caps().name
    }

    pub(crate) fn caps(&self) -> Caps {
        match self {
            Encode::JxlLossy { .. } => Caps {
                name: "jxl-lossy",
                depths: D8_16,
                channels: C_ALL,
                requires_input: None,
                hdr_capable: true,
                writes_iptc: false,
                max_dimension: None,
            },
            Encode::JxlLossless { .. } => Caps {
                name: "jxl-lossless",
                depths: D8_16_F32,
                channels: C_ALL,
                requires_input: None,
                hdr_capable: true,
                writes_iptc: false,
                max_dimension: None,
            },
            Encode::JxlJpegRepack { .. } => Caps {
                name: "jxl-jpeg-repack",
                depths: D8,
                channels: C_NONE,
                requires_input: Some(InputFormat::Jpeg),
                hdr_capable: false,
                writes_iptc: false,
                max_dimension: None,
            },
            Encode::JpegFromJxl => Caps {
                name: "jpeg-from-jxl",
                depths: D8,
                channels: C_NONE,
                requires_input: Some(InputFormat::Jxl),
                hdr_capable: false,
                writes_iptc: false,
                max_dimension: None,
            },
            Encode::Jpeg { .. } => Caps {
                name: "jpeg",
                depths: D8,
                channels: C_JPEG,
                requires_input: None,
                hdr_capable: false,
                writes_iptc: true,
                max_dimension: Some(65535),
            },
            Encode::Png { .. } => Caps {
                name: "png",
                depths: D8_16,
                channels: C_ALL,
                requires_input: None,
                // PNG carries a cICP chunk, so it can signal PQ/HLG.
                hdr_capable: true,
                writes_iptc: false,
                max_dimension: None,
            },
            Encode::Avif { .. } => Caps {
                name: "avif",
                depths: D8_16,
                channels: C_RGB,
                requires_input: None,
                hdr_capable: true,
                writes_iptc: true,
                max_dimension: None,
            },
            Encode::Tiff { .. } => Caps {
                name: "tiff",
                depths: D8_16_F32,
                channels: C_ALL,
                requires_input: None,
                hdr_capable: false,
                writes_iptc: true,
                max_dimension: None,
            },
            Encode::WebP { .. } => Caps {
                name: "webp",
                depths: D8,
                channels: C_RGB,
                requires_input: None,
                hdr_capable: false,
                writes_iptc: false,
                max_dimension: Some(16383),
            },
            Encode::Dng { .. } => Caps {
                name: "dng",
                depths: D8_16,
                channels: C_NONE,
                requires_input: Some(InputFormat::Raw),
                hdr_capable: false,
                writes_iptc: false,
                max_dimension: None,
            },
            // The colour is the DNG's ColorMatrix1, not a profile or CICP.
            Encode::LinearDng { .. } => Caps {
                name: "linear-dng",
                depths: D16_F32,
                channels: C_THREE,
                requires_input: None,
                hdr_capable: false,
                writes_iptc: false,
                max_dimension: None,
            },
            // The master as it stands at the seam, every block kept in the
            // cache's own box.
            Encode::MasterCache { .. } => Caps {
                name: "master-cache",
                depths: D_F32,
                channels: C_ALL,
                requires_input: None,
                hdr_capable: true,
                writes_iptc: true,
                max_dimension: None,
            },
            // The description travels in the report, so it holds anything.
            Encode::Pixels { .. } => Caps {
                name: "pixels",
                depths: D8_16_F32,
                channels: C_ALL,
                requires_input: None,
                hdr_capable: true,
                writes_iptc: false,
                max_dimension: None,
            },
        }
    }

    /// The gain map this encoding writes beside the base, if any.
    pub(crate) fn gain_map(&self) -> Option<&crate::gainmap::GainMapEncode> {
        match self {
            Encode::Jpeg { gain_map, .. } | Encode::Avif { gain_map, .. } => gain_map.as_ref(),
            _ => None,
        }
    }

    /// True for the encoders that copy a bitstream instead of encoding pixels.
    pub(crate) fn is_passthrough(&self) -> bool {
        matches!(
            self,
            Encode::JxlJpegRepack { .. } | Encode::JpegFromJxl | Encode::Dng { .. }
        )
    }
}

/// Which metadata blocks to carry from source to output. Blobs are copied
/// verbatim — PIXL does not parse, rewrite or "fix" tags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MetadataPolicy {
    /// Carry the EXIF block.
    pub exif: bool,
    /// Covers the ICC profile, CICP code points and luminance signalling — they
    /// all answer the same question about the pixels, so they travel together.
    pub icc: bool,
    /// Carry the XMP packet.
    pub xmp: bool,
    /// IPTC-IIM. Carried by JPEG, TIFF and the HEIF family; the other sinks have
    /// no standard place for it and report `iptc: false`.
    pub iptc: bool,
}

impl MetadataPolicy {
    /// Carry every block the sink has a place for.
    pub fn preserve_all() -> Self {
        MetadataPolicy {
            exif: true,
            icc: true,
            xmp: true,
            iptc: true,
        }
    }

    /// Carry no metadata at all.
    pub fn strip_all() -> Self {
        MetadataPolicy {
            exif: false,
            icc: false,
            xmp: false,
            iptc: false,
        }
    }

    /// What a DNG always carries: the camera's own EXIF and nothing else.
    pub fn dng() -> Self {
        MetadataPolicy {
            exif: true,
            icc: false,
            xmp: false,
            iptc: false,
        }
    }
}

/// How `f32` samples become integer samples at the output depth. Every path
/// that leaves the float working space is a quantiser, so this is a top-level
/// knob rather than part of the grade: a 16-bit PNG downscaled to 8 bits in
/// linear light wants it exactly as much as a graded one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Dither {
    /// Round to nearest. What every path does today, and the only setting under
    /// which a 16→16 or 8→8 conversion stays reproducible sample-for-sample.
    None,
    /// Signed triangular-PDF noise of ±1 output step before rounding. Breaks up
    /// banding at 8 bits; costs about half a code value of noise everywhere.
    /// The seed is the caller's: a non-reproducible conversion is not something
    /// this engine ships, and "the engine picks a seed" would be a decision.
    /// Alpha is never dithered — it is not colour.
    TriangularNoise {
        /// Seeds the noise; the same seed gives the same bytes.
        seed: u64,
    },
}

/// How far a JPEG's decode reduces it ([`ConvertRequest::decode_reduce`]):
/// libjpeg-turbo's scaled inverse DCT, which reconstructs each 8 × 8 block
/// at 4 × 4, 2 × 2 or 1 × 1 samples. A side of `n` samples decodes to
/// `ceil(n / d)`. One decode, single-threaded inside libjpeg-turbo: the same
/// bytes at any `threads`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum DecodeReduce {
    /// 1/2 on each side.
    Half,
    /// 1/4 on each side.
    Quarter,
    /// 1/8 on each side: the DC term of each block.
    Eighth,
}

impl DecodeReduce {
    /// The denominator `d`: 2, 4 or 8.
    pub fn denominator(self) -> u32 {
        match self {
            DecodeReduce::Half => 2,
            DecodeReduce::Quarter => 4,
            DecodeReduce::Eighth => 8,
        }
    }

    /// A side of `n` samples, reduced: `ceil(n / d)`.
    pub fn side(self, n: u32) -> u32 {
        n.div_ceil(self.denominator())
    }
}

/// One conversion, fully specified.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ConvertRequest {
    /// Where the input bytes come from.
    pub source: Source,
    /// Where the output goes.
    pub sink: Sink,
    /// The decoder to use.
    pub input: InputFormat,
    /// The output size.
    pub resize: Resize,
    /// The kernel or model that resizes.
    pub resampler: Resampler,
    /// Output sample depth and channel count.
    pub pixel: PixelSpec,
    /// The output format and its settings.
    pub encode: Encode,
    /// Which metadata blocks reach the output.
    pub metadata: MetadataPolicy,
    /// What to do about colour. See [`ColorPolicy`].
    pub color: ColorPolicy,
    /// How a RAW source becomes pixels. Required exactly when `input` is `Raw`
    /// and the target is not DNG; must be absent otherwise.
    pub raw: Option<RawMode>,
    /// A JPEG decoded at a half, a quarter or an eighth of its size, by
    /// libjpeg-turbo's scaled inverse DCT (OBS-1): a thumbnail's decode
    /// without the full-size IDCT. Honoured for `InputFormat::Jpeg` and for
    /// a camera format's JPEG preview under `RawMode::EmbeddedPreview`;
    /// refused by `decode_reduce` for every other decoder (a RAW develop, a
    /// DNG's preview, HEIF, PNG and the rest), a lossless JPEG, a bitmap
    /// preview, `enhance[0]: JpegReconstruct`, the bitstream repacks, a
    /// master cache and `GainMapMode::Apply` (the map is stored against the
    /// full-size base). Carried EXIF is the source's, its pixel dimensions
    /// the full frame's, as after any resize. The decoded frame is `ceil(w / d) × ceil(h / d)`
    /// (`ConvertReport::frame_width` and `frame_height` say it after the
    /// orientation), `limits` hold that frame, and everything after the
    /// decode treats it as the source. `None` decodes at full size, byte for
    /// byte as before.
    pub decode_reduce: Option<DecodeReduce>,
    /// The model behind `Resampler::Ai`. Required exactly when `resampler` is
    /// `Ai`; must be absent otherwise.
    pub upscaler: Option<UpscalerRef>,
    /// A caller-supplied look, run inside the colour stage's float excursion
    /// after the source is linearised and before it is resampled. Orthogonal to
    /// `color`: the policy decides the output's *description*, the grade moves
    /// the *pixels*. `Preserve` + grade keeps the source's tag and changes the
    /// samples under it, which is what "apply a look, keep the profile" means.
    /// Refused on the bitstream copies and with `Resampler::Ai`. On a PQ/HLG
    /// source it needs `hdr` under `Preserve`/`Assign`, runs after the tone
    /// map under `ToneMap`, and before the expansion under `Expand`.
    pub grade: Option<Grade>,
    /// How the float working space is rounded to the output depth. Only engages
    /// on the paths that go through floats (a grade, a tone map, linear
    /// resampling, the model); the integer paths never see it.
    pub dither: Dither,
    /// The working space's white and peak in cd/m², and what happens above
    /// the peak on the way out, for float work on a PQ/HLG source that stays
    /// HDR (a grade, a linear resample, a rotation or `Inspect::Headroom`
    /// under `Preserve`, or under an `Assign` to `Rec2100Pq`/`Rec2100Hlg`).
    /// Required exactly then; refused when the source is SDR or nothing would
    /// use it.
    pub hdr: Option<HdrWorking>,
    /// Render the HDR master for an SDR display instead of writing it — see
    /// [`SdrRendition`]. The policy (`Preserve` or an HDR `Assign` with
    /// `hdr`, or `Expand`) states the master; this takes it down, last, into
    /// an SDR space. A preview is the export request plus this field. `None`
    /// writes the master.
    pub sdr: Option<SdrRendition>,
    /// Which rendition of a gain-map file to read — see
    /// [`GainMapMode`](crate::GainMapMode). Required exactly when the source
    /// carries a gain map (`SourceInfo::gain_map`), refused when it does not.
    pub gain_map: Option<crate::gainmap::GainMapMode>,
    /// How many threads the pixel work may use, `1..=1024`. PIXL owns no pool
    /// and never picks a number: the work is cut into this many contiguous
    /// runs on scoped threads that end before the call returns, and the output
    /// is bit-identical whatever the count (see `src/par.rs`). Encoders keep
    /// their own `threads` in `encode`.
    pub threads: u32,
    /// The largest picture this request may decode or make — see
    /// [`crate::limits::Limits`]. Each format's header is checked before a
    /// pixel buffer is allocated, and a picture past either bound is
    /// [`PixlError::TooLarge`] naming the field that brought it in. `None`
    /// is no cap.
    pub limits: Option<crate::limits::Limits>,
    /// Orientation, straightening and crop. See [`crate::framing`]. `None`
    /// leaves the decoded frame as it is, EXIF tag and all.
    pub framing: Option<Framing>,
    /// Output only this rectangle — a 1:1 preview. See
    /// [`crate::framing::Region`]: a rectangle of the oriented (lens-corrected)
    /// frame, or with a straighten, transform or crop of the framed output.
    pub region: Option<Region>,
    /// Output a mask's coverage plane instead of the picture, so a host can
    /// show what a mask selects. See [`Inspect`].
    pub inspect: Option<Inspect>,
    /// Pictures composited onto the output, in order, after framing and the
    /// resize — a watermark, a logo. See [`crate::color::overlay::Overlay`].
    /// `None` composites nothing; an empty list is refused. Forces the float
    /// pass; with a resize it needs `linear_resample: true`, and it is
    /// refused on the bitstream copies, RAW → DNG, with `inspect`, a
    /// `region` or `Resampler::Ai`.
    pub overlays: Option<Vec<crate::color::overlay::Overlay>>,
    /// Passes that make better pixels out of what the file holds, in order,
    /// straight after decode and orientation — before a region, the grade,
    /// framing's crop and the resize. See [`EnhanceStep`]. `None` runs none;
    /// an empty list is refused. The frame the rest of the request sees is
    /// the chain's output, which is `f32`: the pipeline takes the float path
    /// and rounds once, at `pixel.depth`. With a `region` the chain makes
    /// only that region's part of its output, exactly as the whole run does
    /// (see `enhance::run_models`). Refused on the bitstream copies, RAW →
    /// DNG and with `Resampler::Ai`.
    pub enhance: Option<Vec<EnhanceStep>>,
    /// Lens corrections — distortion, lateral chromatic aberration and
    /// vignetting — stated by the caller as models with their coefficients,
    /// and applied straight after orientation and the enhance chain, before
    /// a region, the grade and framing. See [`crate::lens`]. Everything
    /// after it sees the corrected frame: `frame_width`/`frame_height`,
    /// masks, framing and a region are of it. `None` corrects nothing.
    /// Forces the float pass when it changes a pixel; refused on the
    /// bitstream copies, RAW → DNG and with `Resampler::Ai`.
    pub lens: Option<crate::lens::LensCorrection>,
    /// Clone, heal, red eye and pet eye, placed by the caller, in order —
    /// run after the lens correction and before a region's cut, the grade
    /// and framing, so everything after sees the retouched frame. See
    /// [`crate::retouch`]. `None` retouches nothing. Forces the float pass;
    /// refused on the bitstream copies, RAW → DNG and with `Resampler::Ai`.
    pub retouch: Option<crate::retouch::Retouch>,
    /// Sharpening for the output's size, on the resized picture before the
    /// overlays and the egress — see [`OutputSharpen`]. `None` sharpens
    /// nothing. Forces the float pass; with a resize it needs
    /// `linear_resample: true`, and it is refused on the bitstream copies,
    /// RAW → DNG, with `inspect`, a `region` or `Resampler::Ai`.
    pub output_sharpen: Option<OutputSharpen>,
    /// Measure the conversion's own pixels and return the numbers as
    /// `ConvertReport::stats` — the preview's histogram from the render
    /// itself, in the same call. See [`Measure`]. `None` measures nothing.
    /// Refused on the bitstream copies and RAW → DNG, which never decode.
    pub measure: Option<Measure>,
    /// A flag the caller may set from another thread to stop the call — see
    /// [`CancelToken`]. Checked at every stage boundary and between the
    /// operations of a grade, never inside a codec; a cancelled call returns
    /// [`PixlError::Cancelled`] and writes nothing. `None` cannot be
    /// cancelled. Never part of a preset: the JSON form leaves it out.
    #[serde(skip)]
    pub cancel: Option<std::sync::Arc<CancelToken>>,
    /// Models the caller has loaded — see [`crate::ModelSession`]. A model of
    /// the request (`upscaler.model` under `Resampler::Ai`, an enhance
    /// step's model, an AI remove's) whose `ModelRef` equals a session's
    /// exactly runs on that session instead of loading its file; a session
    /// no model matches, or two of one model, are refused by `sessions[i]`.
    /// Empty loads every model for the call. Never part of a preset: the
    /// JSON form leaves it out.
    #[serde(skip)]
    pub sessions: Vec<std::sync::Arc<crate::ai::session::ModelSession>>,
}

/// An HDR master rendered for an SDR display: the display tone map at the
/// egress, and a look for the SDR rendition alone.
///
/// The grade runs on the HDR working buffer (1.0 = the master's reference
/// white), exactly as it does for the HDR export; only then, at the egress,
/// is the master taken down:
///
/// ```text
/// working × white → nits → the master's limit at its peak   (the HDR master)
///   → operator(source_peak_nits → target_peak_nits)         (1.0 = SDR white)
///   → grade                                                 (display-referred)
///   → gamut → into `to`, rounded once at the output depth
/// ```
///
/// So one grade renders one picture twice — the HDR export and this — and the
/// rendition equals a `ColorPolicy::ToneMap` of the export with the same
/// numbers. `light_level` and `limit` in the report describe the master, which
/// is measured before it is taken down; the output carries no light level.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SdrRendition {
    /// The SDR space to render into (not `Rec2100Pq`/`Rec2100Hlg`).
    pub to: ColorSpaceRef,
    /// How highlights roll off, as `ToneMap`'s operator.
    pub operator: ToneMapOperator,
    /// What the operator's curve is applied to, as `ToneMap`'s mode.
    pub mode: ToneMapMode,
    /// The master's luminance the operator maps to `target_peak_nits`, in
    /// cd/m² — usually the master's own peak (`hdr.peak_nits`,
    /// `Expand::peak_nits`).
    pub source_peak_nits: f32,
    /// What SDR white stands for, in cd/m²: 100 for a reference display, 203
    /// for BT.2408's graphics white.
    pub target_peak_nits: f32,
    /// What happens to colours outside `to`.
    pub gamut: GamutMap,
    /// Intent for the final move into `to`.
    pub intent: RenderingIntent,
    /// Map the working space's black to `to`'s black.
    pub black_point_compensation: bool,
    /// A look for the SDR rendition only (Lightroom's "Preview for SDR
    /// display"): run after the operator on display-referred values — the
    /// linear working space with 1.0 = SDR white, an SDR pipeline's rules —
    /// and before
    /// the gamut map, so what it pushes out of gamut is mapped as `gamut`
    /// says. It never touches the HDR master. Its geometry is the output's:
    /// normalised coordinates are fractions of the output, radii in its
    /// pixels. Refused with a `region`, and with a resize under
    /// `linear_resample: false` (the resize would come after it, on
    /// integers).
    pub grade: Option<Grade>,
}

/// Which plane to output with the picture.
///
/// The sink receives the picture; the plane is the render's `inspect` output
/// (a `Value::Plane`, `0.0` at black and `1.0` at full scale, unrounded),
/// framed, cut to the region and resized like the picture. It is not colour:
/// the request must say `metadata: strip_all()` and `dither: None`, keep
/// `pixel.channels` `None` or `Some(1)` (it describes the plane) and name a
/// sink that could take one channel. (`GradeInput` and `Beside` have their
/// own rules.)
///
/// Not `Copy` since 0.21.0: `GamutWarning` carries a profile.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Inspect {
    /// `grade.layers[layer].mask`'s coverage, evaluated exactly where the
    /// grade evaluates it — on the layer's input, in the pipeline the
    /// request states — so what a host overlays is what the grade used.
    /// Any colour policy (0.21.0, E39): under a `ToneMap` the layer's input
    /// is the tone-mapped picture, and so is what a range mask keys on.
    LayerMask {
        /// Index into `grade.layers`, from 0.
        layer: u32,
    },
    /// The coverage of the `group`-th `GradeOp::Masked` in
    /// `grade.layers[layer]`, counted in evaluation order: stage by stage,
    /// operation by operation, on the group's input. Any colour policy, as
    /// `LayerMask`.
    GroupMask {
        /// Index into `grade.layers`, from 0.
        layer: u32,
        /// Index of the masked group within that layer, from 0.
        group: u32,
    },
    /// The key of the `qualifier`-th `GradeOp::Qualifier` in
    /// `grade.layers[layer]` (0.21.0, E77), wherever it sits: counted in
    /// evaluation order, stage by stage, operation by operation, a masked
    /// group's own operations in their place inside it (the rule
    /// `GroupMask` counts by). The plane is the key exactly as the op
    /// applies its correction through it: `key_weight` on the op's input
    /// (in its stage's space, after every op before it), inverted when
    /// `key.invert`, blurred by `key.blur_radius` — before the correction
    /// and before the op's `smoothing`, and not multiplied by an enclosing
    /// group's mask or the layer's. Any colour policy, as `LayerMask`. A
    /// qualifier inside a group that selects nothing, or in a layer that is
    /// off, is still keyed for the plane (on a copy; the picture is not
    /// touched). Refused by `inspect.qualifier` past the layer's count.
    QualifierKey {
        /// Index into `grade.layers`, from 0.
        layer: u32,
        /// Index of the qualifier within that layer, from 0.
        qualifier: u32,
    },
    /// Where the HDR picture sits above its white: per pixel
    /// `clamp(log2(Y / white) / stops, 0, 1)`, measured on the pixels the
    /// HDR egress produces — after the grade, framing, the resize and the
    /// limit, just before they would be encoded — with `Y` their Rec.2020
    /// luminance in cd/m² and `white` the working white
    /// (`LightLevel::working_white_nits`). 0 at and below white, 1 at `stops`
    /// stops above it. Needs a conversion that produces PQ/HLG pixels:
    /// `Preserve` or an HDR `Assign` of a PQ/HLG source with `hdr`,
    /// `Expand`, or a `ToneMap` into an HDR space (whose white is its peak,
    /// so the plane is 0 there). The sink is given the HDR picture, so it
    /// must be able to carry PQ/HLG; the plane is the `inspect` output.
    Headroom {
        /// Stops above white that read as 1.0; positive and finite, refused
        /// by `inspect.stops`.
        stops: f32,
    },
    /// The grade's input itself (Pass 116b), the frame a host uploads as a
    /// [`crate::GpuFrame`]: the working buffer as the grade would receive it
    /// (linear PixlRGB, unclipped, after the ingest, the lens, the retouch
    /// and the master's look), written by `Encode::Pixels` F16 or F32 with
    /// the linear PixlRGB profile and no egress. The request is the export's
    /// with no grade, framing, resize, region, overlays, output sharpening,
    /// `sdr` or measurement, `pixel.depth` F32, `dither: None` and
    /// `metadata` the ICC profile alone; anything else is refused by
    /// `inspect`. `pixel.channels` is honoured as on any render (0.21.0,
    /// E61): `None` keeps the source's channels (RGB, or RGBA with its alpha
    /// untouched), `Some(4)` adds an opaque alpha to an RGB source (exactly
    /// 1.0), `Some(3)` drops an alpha, and either expands a grey source to
    /// RGB; anything else is refused by `inspect`. A grey source with
    /// `None` is refused by `inspect` (a frame is RGB).
    GradeInput,
    /// Soft proofing's gamut warning (0.21.0, E22): per pixel, how far the
    /// picture lies from what the output profile `to` can reproduce, as a
    /// CIEDE2000 distance over `scale` — `clamp(ΔE00 / scale, 0, 1)`.
    ///
    /// Measured on the working buffer the egress would receive (linear
    /// PixlRGB, after the grade, framing, the resize, output sharpening and
    /// the overlays), so a region is the full plane, cut. Each pixel goes
    /// into `to` with `intent` and `black_point_compensation` (Little CMS,
    /// floats), every device channel held to its encoding's range (0..1;
    /// CMYK 0..100 %: a device makes nothing past its own colorants), and
    /// back to CIELAB (D50) from `to`; the distance is ΔE00 between that and
    /// the pixel's own CIELAB. The way back, and the pixel's own CIELAB,
    /// are relative colorimetric — absolute colorimetric when `intent` is,
    /// so paper white is simulated. A colour inside `to`'s gamut comes back
    /// where it was (ΔE00 ≈ 0 for a colorimetric intent; a perceptual
    /// intent moves in-gamut colours too, and the plane says by how much).
    /// A grey picture is measured as the neutral it is; alpha is ignored.
    ///
    /// The plane follows the inspection rules above. `to` is an RGB, CMYK or
    /// grey profile (an `Icc`, or a built-in space), never PQ/HLG; `scale`
    /// is a positive ΔE00 (refused by `inspect.to`, `inspect.scale`).
    /// Refused by `inspect` on an HDR render (a `hdr` block, `Expand`, an
    /// HDR `ToneMap` or `Assign`, `Master`): an SDR profile has nothing to
    /// say about light above white. PIXL decides no threshold: the host
    /// draws the warning where the plane passes its own.
    GamutWarning {
        /// The output device's profile to proof against.
        to: ColorSpaceRef,
        /// The rendering intent into `to`.
        intent: RenderingIntent,
        /// Map black to black on the way into `to`.
        black_point_compensation: bool,
        /// The ΔE00 that reads as 1.0 in the plane; positive.
        scale: f32,
    },
    /// The picture as the request renders it, and one mask's plane beside
    /// it from the same render (0.21.0, E38): `ConvertReport::beside`. The
    /// picture is byte for byte the render with `inspect: None`, under
    /// every rule of a normal render (colour, metadata, dither, channels,
    /// sink); the plane is the one the matching inspection
    /// (`LayerMask`, `GroupMask`, `QualifierKey`) would output, cut by the
    /// region, framed and resized as the picture is (a resize after the
    /// egress, `linear_resample: false`, resizes the plane's floats with the
    /// same kernel), and rounded once to `depth`. Refused where that
    /// inspection would be (no grade, no such layer or mask, by
    /// `inspect.mask` and its fields), on the GPU (by `inspect`: it runs no
    /// masks), with `Resampler::Ai`, and wherever a grade itself is.
    Beside {
        /// Which plane of the grade to return.
        mask: MaskProbe,
        /// The sample depth the plane is rounded to.
        depth: Depth,
    },
}

/// Which plane of a grade [`Inspect::Beside`] returns: the plane the
/// inspection of the same name outputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum MaskProbe {
    /// As [`Inspect::LayerMask`].
    LayerMask {
        /// Index into `grade.layers`, from 0.
        layer: u32,
    },
    /// As [`Inspect::GroupMask`].
    GroupMask {
        /// Index into `grade.layers`, from 0.
        layer: u32,
        /// Index of the masked group within that layer, from 0.
        group: u32,
    },
    /// As [`Inspect::QualifierKey`].
    QualifierKey {
        /// Index into `grade.layers`, from 0.
        layer: u32,
        /// Index of the qualifier within that layer, from 0.
        qualifier: u32,
    },
}

impl MaskProbe {
    /// The layer the plane belongs to.
    pub fn layer(&self) -> u32 {
        match *self {
            MaskProbe::LayerMask { layer }
            | MaskProbe::GroupMask { layer, .. }
            | MaskProbe::QualifierKey { layer, .. } => layer,
        }
    }
}

impl Inspect {
    /// The grade's plane this inspection reads, and whether it is output
    /// beside the picture (`true`) or in place of it.
    pub(crate) fn mask_probe(&self) -> Option<(MaskProbe, bool)> {
        match *self {
            Inspect::LayerMask { layer } => Some((MaskProbe::LayerMask { layer }, false)),
            Inspect::GroupMask { layer, group } => {
                Some((MaskProbe::GroupMask { layer, group }, false))
            }
            Inspect::QualifierKey { layer, qualifier } => {
                Some((MaskProbe::QualifierKey { layer, qualifier }, false))
            }
            Inspect::Beside { mask, .. } => Some((mask, true)),
            Inspect::Headroom { .. } | Inspect::GradeInput | Inspect::GamutWarning { .. } => None,
        }
    }

    /// Whether the output is one grey plane in place of the picture (every
    /// inspection but `GradeInput` and `Beside`): `pixel.channels` then
    /// describes the plane, and the picture's channel step is skipped.
    pub fn is_plane(&self) -> bool {
        !matches!(self, Inspect::GradeInput | Inspect::Beside { .. })
    }
}

/// What one step of the enhance chain did, in the order the steps ran.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum EnhanceStepReport {
    JpegReconstruct(JpegReconstructReport),
    Model(ModelStepReport),
    Upscale(ModelStepReport),
}

/// What a model step of the enhance chain did.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ModelStepReport {
    /// The model that ran.
    pub model: crate::ai::ModelRan,
    /// The encoding the model was shown (under `ModelSpace::PixlRgb`, the
    /// curve and its numbers).
    pub model_space: String,
    /// 1 for a restoring model; the factor for an upscaler.
    pub scale: u8,
    /// Model passes over the colour (alpha through the model adds as many).
    pub tiles: u32,
    /// Building the session; 0 on a caller's `ModelSession`.
    pub model_load_ms: u64,
    /// On a caller's `ModelSession`, how long the step waited for it.
    pub session_wait_ms: Option<u64>,
    pub model_ms: u64,
    /// Samples clipped into `0..=1` on the way into the model. Under
    /// `ModelSpace::PixlRgb`: samples past the curve's peak, clamped to it,
    /// and samples that were not a number, shown as 0.
    pub input_clipped: u64,
    /// Samples the model produced outside `0..=1` (`−1..=1` under
    /// `ModelSpace::PixlRgb`), clamped.
    pub output_clamped: u64,
    /// Of the model's output values, those that were NaN or infinite (Pass
    /// 98): each became 0 (NaN) or a bound, and is in `output_clamped` too.
    /// Not 0 says the model misbehaved on this picture.
    pub non_finite: u64,
    /// The blend kept (1 for an upscaler).
    pub strength: f32,
    /// One line per conditioning input with the number the model was given,
    /// and where it came from (`"channel 0.0314 = measured σ̂ 0.0236 × 1.33"`).
    pub conditioning: Vec<String>,
    /// A grey image was shown to the model as three equal channels and came
    /// back as their mean.
    pub grey_as_rgb: bool,
    /// How alpha was enlarged, for an upscaler over an image with alpha.
    pub alpha: Option<AlphaUpscale>,
}

/// What [`JpegReconstruct`] read and did.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct JpegReconstructReport {
    /// `"YCbCr"`, `"RGB"` or `"grey"`: how the components are interpreted.
    pub colour: String,
    pub components: u8,
    /// The chroma layout as stored: `"4:4:4"`, `"4:2:2"`, `"4:2:0"`,
    /// `"4:4:0"`, `"grey"`, or each component's sampling factors when the
    /// chroma components differ.
    pub sampling: String,
    pub progressive: bool,
    pub iterations: u32,
    pub second_order: f32,
    pub fidelity: f32,
    pub chroma: Option<ChromaUpsample>,
    /// The solve, the chroma upsampling and the colour conversion.
    pub solve_ms: u64,
    /// Every coefficient of every component checked after the solve.
    pub coefficients: u64,
    /// Coefficients of the reconstruction that do not re-quantise to the
    /// file's value, recounted in `f64` from the planes the solver produced
    /// (before chroma upsampling and colour conversion). 0 is the proof that
    /// the output is an image this JPEG could have been made from.
    pub requantised_mismatches: u64,
    /// Output samples outside `0..=1` after colour conversion. They are
    /// clipped where the pixels are rounded, as a decoder clips them.
    pub out_of_range_samples: u64,
}

/// What a transcode's output colour description is.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ColorReport {
    /// Human-readable description of the space the output pixels are in.
    pub space: String,
    /// How the *source's* colour was determined. `Assumed` means nothing in the
    /// file said, so downstream colour is advisory.
    pub source: ColorSource,
    /// Whether an ICC profile was written.
    pub icc_written: bool,
    /// Whether CICP code points were written.
    pub cicp_written: bool,
}

/// The content light level of produced HDR pixels, in cd/m².
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct LightLevel {
    /// MaxCLL: the brightest channel of any pixel.
    pub max_cll_nits: f32,
    /// MaxFALL: the mean over pixels of each pixel's brightest channel.
    pub max_fall_nits: f32,
    /// The luminance the working space's `1.0` stood for while the pixels
    /// were worked on: the reference white, the tone map's target peak, or
    /// the expansion's SDR white (100 for BT.2446).
    pub working_white_nits: f32,
    /// `log2(max_cll_nits / working_white_nits)`: how many stops above its
    /// white the brightest channel reaches. Negative when nothing reaches
    /// white (always the case, or zero, after a tone map into an HDR space,
    /// whose white is its peak); `None` for a black frame.
    pub headroom_stops: Option<f32>,
}

impl LightLevel {
    pub(crate) fn measured(max_cll_nits: f32, max_fall_nits: f32, working_white_nits: f32) -> Self {
        LightLevel {
            max_cll_nits,
            max_fall_nits,
            working_white_nits,
            headroom_stops: (max_cll_nits > 0.0)
                .then(|| (max_cll_nits / working_white_nits).log2()),
        }
    }
}

/// Where precision went. Every conversion has one; read it rather than assuming
/// a path was lossless. Everything here is something the engine itself did —
/// deliberately absent is any "you matched the source" flag, because `convert`
/// never re-probes its own input and cannot know; that comparison belongs to
/// the caller, with `suggest_encode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct LossReport {
    /// Bits per sample of the source file.
    pub source_bits: u8,
    /// Bits per sample written.
    pub output_bits: u8,
    /// Roundings to integer between decode and encode, not counting the
    /// encoder's own. 1 is the floor for any path that touches pixels; 0 means
    /// nothing was rounded (a bitstream copy, or a Preserve at the source depth).
    pub quantisations: u32,
    /// The noise added before rounding.
    pub dither: Dither,
    /// Whether every pixel operation happened inside one `f32` excursion, so
    /// `quantisations` is 1 by construction.
    pub single_float_pass: bool,
    /// The picture was resized.
    pub resampled: bool,
    /// How many times the picture was resampled through a geometric map
    /// between decode and the resize: a lens correction's warp and a
    /// straighten each count one. Each is a resample, not a rounding — both
    /// happen inside the one float pass.
    pub warps: u32,
    /// The output has a different channel count from the decoded picture.
    pub channels_changed: bool,
    /// The output holds fewer bits per sample than the source.
    pub depth_narrowed: bool,
    /// The pixels were converted to another colour space or rendering.
    pub colour_transformed: bool,
    /// A grade ran.
    pub graded: bool,
    /// The encoder discards information.
    pub lossy_encoder: bool,
    /// The encoder stores chroma below full resolution.
    pub chroma_subsampled: bool,
    /// Pixels were estimated beyond what the file determines: a
    /// reconstruction chose among the images the file allows (any
    /// `JpegReconstruct` with iterations above 0), a model made detail up, or
    /// a content-aware fill (`RetouchStep::Fill`) rebuilt a hole. A clone, a
    /// heal and the eye fixes are the caller's edits and do not set it.
    /// Precision above `source_bits` is then an estimate, not a reading. The
    /// exact float decode (`iterations: 0`) is not synthesised: its extra
    /// bits are the file's own arithmetic, left unrounded.
    pub synthesised: bool,
}

impl LossReport {
    /// The report for a path that copies a bitstream and never decodes pixels.
    pub(crate) fn bit_exact(bits: u8) -> Self {
        LossReport {
            source_bits: bits,
            output_bits: bits,
            quantisations: 0,
            dither: Dither::None,
            single_float_pass: false,
            resampled: false,
            warps: 0,
            channels_changed: false,
            depth_narrowed: false,
            colour_transformed: false,
            graded: false,
            lossy_encoder: false,
            chroma_subsampled: false,
            synthesised: false,
        }
    }
}

/// What [`crate::transcode`] did: a byte-exact transcode, which never
/// decodes a pixel.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct TranscodeReport {
    /// The source's size, bytes.
    pub input_bytes: u64,
    /// The written output's size, bytes.
    pub output_bytes: u64,
    /// The output's dimensions, pixels. For `Encode::Dng`, the stored raw
    /// image.
    pub width: u32,
    /// The output's height in pixels.
    pub height: u32,
    /// Channels per pixel of the output.
    pub channels: u8,
    /// The output's sample depth.
    pub depth: Depth,
    /// Time spent writing the output, milliseconds.
    pub encode_ms: u64,
    /// The output's bytes: present only when `Sink::Bytes` was requested.
    pub output: Option<Vec<u8>>,
    /// What metadata actually landed in the output — never assume, read this.
    pub metadata_written: MetadataPolicy,
    /// What the output's colour description is.
    pub color: ColorReport,
    /// Where precision went: a transcode rounds nothing.
    pub loss: LossReport,
    /// Present for `Encode::Dng`: what the written DNG holds.
    pub dng: Option<DngWritten>,
}

/// One check of the pixels between two stages (Pass 98). A failed check is
/// never reported here: it refuses the request (`PixlError::Invariant`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CheckReport {
    /// What ran just before: `ingest`, `lens`, `tone map`, `retouch`,
    /// `look`, `grade`, `framing`, `resample`, `output sharpen`,
    /// `overlays`, `sdr rendition`, `egress`, `output` (an F32 output's
    /// bytes), `gain map`; or `output description`, the honesty check on
    /// the plan (`samples` 0).
    pub stage: String,
    /// The grade field just checked: an op (`grade.layers[0].stages[1].ops[2]`,
    /// a masked group's `….ops[2].ops[0]`, the SDR rendition's
    /// `sdr.grade.…`) or a layer's composite (`grade.layers[0]`). `None`
    /// outside the grade. The same text leads an `Invariant`'s detail, so a
    /// host maps a refusal to its own layer and op list.
    pub op: Option<String>,
    /// The samples looked at (colour and alpha).
    pub samples: u64,
    /// What the check cost, in **microseconds**: the one µs field in a
    /// report. A check at 24 MP takes a few milliseconds, which `_ms` would
    /// round away.
    pub check_us: u64,
}

/// What a DNG PIXL wrote holds.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct DngWritten {
    /// How the raw image is stored: `"uncompressed"`, `"lossless JPEG,
    /// predictor 1, 2 components"`, `"deflate, floating-point predictor"`.
    pub compression: String,
    /// The stored raw image, photosites (before its default crop).
    pub width: u32,
    /// The stored height in photosites.
    pub height: u32,
    /// 1 for a mosaic, 3 for LinearRaw.
    pub samples_per_pixel: u8,
    /// Samples are floating point rather than integers.
    pub floating_point: bool,
    /// WhiteLevel, per sample (1.0 for floats, which state none).
    pub white_level: Vec<f32>,
    /// BlackLevelRepeatDim, rows × columns.
    pub black_repeat: Vec<u32>,
    /// BaselineExposure, stops.
    pub baseline_exposure: f32,
    /// The colour matrices written, by illuminant (`"A"`, `"D65"`), in order.
    pub matrices: Vec<String>,
    /// A JPEG preview was written.
    pub preview: bool,
    /// A thumbnail was written.
    pub thumbnail: bool,
    /// The original RAW file is embedded.
    pub original_embedded: bool,
    /// Whether the camera's MakerNote travels (as DNGPrivateData).
    pub maker_note: bool,
    /// How many opcode lists were carried from a DNG source.
    pub opcode_lists: u32,
    /// What was left out or changed, and why.
    pub notes: Vec<String>,
}

/// What a [`RawMode::Scene`] develop did, with every number it used.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RawReport {
    /// The white the frame was balanced for, as CIE xy and in the
    /// `WhiteBalance` op's model (`None` where it lies outside what the op
    /// can name).
    pub white_x: f32,
    pub white_y: f32,
    pub white_temperature_kelvin: Option<f32>,
    pub white_tint: Option<f32>,
    /// The white's correlated colour temperature the matrices were
    /// interpolated at, in kelvin.
    pub interpolated_at_kelvin: f32,
    /// Which of [`CameraProfile`]'s two paths took the white-balanced
    /// camera into the working space.
    pub colour_path: ColourPath,
    /// Each calibration of the camera's colour that took part, with its
    /// illuminant's temperature, its weight (they sum to 1) and where its
    /// matrices came from.
    pub matrices: Vec<RawMatrixWeight>,
    /// The white-balance multipliers per colour (R, G, B), the smallest 1.
    pub multipliers: Vec<f32>,
    /// Camera RGB (white-balanced) → the working space, linear PixlRGB,
    /// row-major 3 × 3 (Pass 78; `camera_to_rec2020` before it).
    pub camera_to_working: Vec<f32>,
    /// The demosaic that ran and the colour filter array it read, as
    /// demosaiced (the active area's phase): `"PPG, Bayer RGGB"` or
    /// `"Markesteijn one-pass, X-Trans"`.
    pub demosaic: String,
    pub highlights: Highlights,
    /// Photosites at or above the clip level (0.987 of sensor clip for
    /// `InpaintOpposed`, sensor clip otherwise; `Diffused` counts as
    /// `Unclipped` does).
    pub clipped_photosites: u64,
    /// Samples the highlight step changed: photosites rebuilt
    /// (`InpaintOpposed`), pixels blended (`Blend`) or rebuilt (`Diffused`),
    /// samples clamped (`Clip`, both passes), 0 for `Unclipped`.
    pub highlight_changes: u64,
    /// Defective photosites repaired on the mosaic before the demosaic:
    /// a photosite standing more than half of full scale from the median
    /// of — and from every — same-colour neighbour was replaced by that
    /// median. A genuine single-photosite feature at that isolation (a
    /// star, a catchlight glint) is repaired too; this count says how
    /// much was touched. 0 when no photosite qualified.
    pub defective_photosites: u64,
    /// Present when `denoise` ran: the σ̂ the denoiser measured per plane,
    /// in linear light.
    pub denoise: Option<RawDenoiseReport>,
    /// Present when `mosaic_denoise` ran: the model, each plane's noise as
    /// the transform used it, and what it cost.
    pub mosaic_denoise: Option<crate::raw::mosaic_denoise::MosaicDenoiseReport>,
    /// Present when a learned demosaic ran (`demosaic: Model`): the model,
    /// what it cost, and the pixels the highlight rule gave the classic
    /// demosaic's value. `demosaic` names both.
    pub demosaic_model: Option<crate::raw::demosaic_model::DemosaicModelReport>,
    /// What decoded the file: `"LibRaw 0.22.2"`.
    pub decoder: String,
    /// Present when a DCP's tables ran (`CameraColour::Dcp`, E21): which,
    /// their sizes and encodings, and the HueSatMaps' weights at the white.
    pub profile_tables: Option<String>,
}

/// The noise the RAW develop's denoiser measured, before it changed anything.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RawDenoiseReport {
    /// The à trous levels `reach` took on this frame (`Denoise`'s `K`).
    pub levels: u32,
    /// How far they reach, in pixels: `2 × (2^levels − 1)`.
    pub reach_px: u32,
    /// The working space's luminance plane's noise; `None` when
    /// `luminance` was 0.
    pub luminance: Option<PlaneNoise>,
    /// The same for the two chroma differences (each binned by its own
    /// channel); empty when `color` was 0.
    pub chroma: Vec<PlaneNoise>,
}

/// One plane's noise as `Denoise` measured and used it, separably: band
/// `k` at a pixel is thresholded at `amplitude × shape[k]`, the amplitude
/// interpolated between the bins at the pixel's signal (the maths is on
/// [`crate::color::grade::Denoise`]).
#[derive(Debug, Clone, PartialEq, Default, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PlaneNoise {
    /// Each band's σ over the finest band's on the frame's flattest tiles,
    /// finest first (`1.0` first), never rising across bands.
    pub shape: Vec<f32>,
    /// The same as read, before the cap.
    pub shape_read: Vec<f32>,
    pub bins: Vec<NoiseBin>,
}

/// One brightness bin of a plane's noise, as `Denoise` measured and used it
/// (the maths is on [`crate::color::grade::Denoise`]).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct NoiseBin {
    /// The signal level the bin stands for: the median, over its flat tiles,
    /// of the tile's mean of the plane's key (the luminance, or the chroma
    /// plane's own channel).
    pub level: f32,
    /// The tiles in the bin, and the flat ones its noise was read on.
    pub tiles: u32,
    pub flat_tiles: u32,
    /// The finest band's noise standard deviation in the bin, as used: what
    /// it read, held to at most 1.5 × its neighbours' reads.
    pub amplitude: f32,
    /// What it read.
    pub amplitude_read: f32,
}

/// One calibration's part in a [`RawReport`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct RawMatrixWeight {
    /// The EXIF/DNG light-source name of its calibration illuminant
    /// (`"Other"` for a light stated by its chromaticity).
    pub illuminant: String,
    pub temperature_kelvin: f32,
    pub weight: f32,
    /// Where its matrices came from: `"LibRaw 0.22.2's table"` (a camera
    /// format), the DNG tags it was built from (`"ColorMatrix2 ·
    /// CameraCalibration2 · AnalogBalance; ForwardMatrix2"`), or the
    /// stated calibration (`"stated illuminants[1]"`, with the same list of
    /// what it held).
    pub source: String,
}

/// Which path took a RAW's white-balanced camera into the output's
/// primaries ([`CameraProfile`] states both).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ColourPath {
    /// The inverse of the row-normalised colour matrices.
    ColorMatrix,
    /// The forward matrices, through D50.
    ForwardMatrix,
}

/// What a source actually is. Returned by [`crate::probe`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SourceInfo {
    /// The format PIXL detected, as a lowercase token.
    pub format: String,
    /// The `InputFormat` to put in a request for this source.
    pub input: InputFormat,
    /// Width in pixels of the frame `convert` decodes.
    pub width: u32,
    /// Height in pixels of the frame `convert` decodes.
    pub height: u32,
    /// Samples per pixel, 1–4.
    pub channels: u8,
    /// Storage depth of a decoded buffer.
    pub depth: Depth,
    /// Significant bits per sample in the file itself — 10 or 12 for a deep HEIF,
    /// where `depth` would say `Sixteen`.
    pub bits: u8,
    /// The source's size, bytes.
    pub bytes: u64,
    /// The file carries EXIF.
    pub has_exif: bool,
    /// The file carries an ICC profile.
    pub has_icc: bool,
    /// The file carries XMP.
    pub has_xmp: bool,
    /// The file states its colour by CICP code points.
    pub has_cicp: bool,
    /// The file carries IPTC-IIM.
    pub has_iptc: bool,
    /// Human-readable colour space description.
    pub color: String,
    /// How that description was arrived at.
    pub color_source: ColorSource,
    /// The transfer: SDR, PQ or HLG (by the file's CICP).
    pub transfer: crate::color::SignalTransfer,
    /// The peak luminance the file declares for its content, in cd/m² (HEIF
    /// `clli`/`mdcv`, PNG `cLLi`/`mDCv`, JXL `intensity_target`). What
    /// `Peak::FromFile` would use for tone mapping; absent when the file is silent.
    pub peak_nits: Option<f32>,
    /// The orientation (EXIF values, 1–8) still to apply to the frame
    /// `convert` decodes — what `Framing::orientation` should state to show
    /// it upright. `None` when the file states none or it is unreadable. It
    /// is the EXIF tag, except where the decode turns the frame itself,
    /// which leaves nothing to apply, so this is 1 and the file's own value is
    /// `exif_orientation`:
    /// - a HEIF whose `irot`/`imir` libheif applies (`width`/`height` are the
    ///   upright frame's);
    /// - a JPEG XL whose codestream states an orientation (a repacked JPEG's),
    ///   which libjxl applies (`width`/`height` are the upright frame's);
    /// - a RAW, which every call develops upright (`width`/`height` are the
    ///   stored sensor's, turned: the sides swapped for EXIF 5–8; the
    ///   developed frame is its active area or crop of that).
    pub orientation: Option<u16>,
    /// The EXIF Orientation tag as the file states it (1–8; a RAW's is the
    /// camera's, as LibRaw or PIXL's DNG reader reads it). `None` when absent
    /// or unreadable. Informational: `orientation` is the one to act on.
    pub exif_orientation: Option<u16>,
    /// True when the pixels are an undemosaiced sensor mosaic.
    pub is_raw_mosaic: bool,
    /// A RAW's colour filter array, when PIXL demosaics it: which learned
    /// demosaic fits (`SceneDemosaic::Model`'s `cfa`). `None` for any other
    /// filter, a linear DNG or a source that is not RAW.
    pub raw_cfa: Option<crate::raw::demosaic_model::RawCfa>,
    /// What a JPEG says about its own encoding. `Some` only when `input` is
    /// `Jpeg`; what [`crate::suggest_encode`] reads.
    pub jpeg: Option<crate::source_info::JpegInfo>,
    /// What a HEIC or AVIF says about its own encoding. `Some` only for `Heif`.
    pub heif: Option<crate::source_info::HeifInfo>,
    /// What a PNG says about its own encoding. `Some` only for `Png`.
    pub png: Option<crate::source_info::PngInfo>,
    /// What a WebP says about its own encoding. `Some` only for `WebP`.
    pub webp: Option<crate::source_info::WebpInfo>,
    /// What a JPEG XL says about its own encoding. `Some` only for `Jxl`.
    pub jxl: Option<crate::source_info::JxlInfo>,
    /// What a TIFF says about its own encoding. `Some` only for `Tiff`.
    pub tiff: Option<crate::source_info::TiffInfo>,
    /// What a DNG says about itself (its version, compression, opcode lists).
    /// `Some` only for a DNG.
    pub dng: Option<crate::source_info::DngInfo>,
    /// For a RAW, the white the camera balanced for when the picture was
    /// taken, when it recorded one and it can be mapped to CIE xy. `None` for
    /// every other format.
    pub as_shot_white: Option<crate::source_info::WhitePoint>,
    /// For a three-colour RAW, the camera colour `CameraColour::Container`
    /// develops with, in [`CameraProfile`]'s terms: LibRaw's matrix for a
    /// camera format, a DNG's own tags as PIXL takes them (a calibration
    /// only where the signatures match, forward matrices only where every
    /// colour matrix has one). Stated back as `CameraColour::Stated`, it
    /// develops as `Container` does, byte for byte (but for a DNG with two
    /// calibrations at one temperature, which a stated profile refuses).
    /// `None` for every other format, and for a RAW with no usable
    /// three-colour matrix.
    pub camera_profile: Option<CameraProfile>,
    /// For a RAW that names its camera, those names and which versions of
    /// PIXL's camera database hold it (`CameraColour::Pixl { version }`).
    /// `None` for every other format.
    pub camera_colour: Option<crate::source_info::CameraColourInfo>,
    /// Present when the file carries a gain map: which kind, the map's
    /// geometry, and the headroom it can reach. A request reading such a file
    /// must name `gain_map`.
    pub gain_map: Option<crate::gainmap::GainMapInfo>,
    /// What the file records about the lens and the shot, from its EXIF (or
    /// a RAW's own metadata), when it records any of it. Reported, never
    /// acted on: a lens correction is the caller's [`crate::lens`] request.
    pub lens: Option<crate::source_info::ShotLens>,
    /// Present when the file is a PIXL master cache (then `input` is
    /// `InputFormat::MasterCache`): the engine that made it, the original's
    /// SHA-256 and format, and the fields it holds a render to. The rest of
    /// this record describes the cache's own codestream.
    pub master_cache: Option<crate::master_cache::MasterCacheInfo>,
    /// A RAW's embedded previews (OBS-1), read from the container without
    /// decoding a pixel, in the order `RawMode::EmbeddedPreview` tries them:
    /// the first `decodable` one is the frame it makes (unless its bytes
    /// fail to decode), at the upright size stated here, and `reducible`
    /// says whether `decode_reduce` can read it. A host sizes a thumbnail's
    /// `Resize` from this entry, not from the sensor's `width`/`height`.
    /// Empty for every other format, and for a RAW carrying none. Read
    /// back from JSON without it, empty.
    #[serde(default)]
    pub raw_previews: Vec<crate::source_info::RawPreview>,
}

// ── Validation ────────────────────────────────────────────────────────────────

fn check_range(field: &str, value: u64, lo: u64, hi: u64) -> Result<(), PixlError> {
    if !(lo..=hi).contains(&value) {
        return Err(PixlError::invalid(
            field,
            format!("must be {lo}–{hi}, got {value}"),
        ));
    }
    Ok(())
}

fn check_effort(effort: u8) -> Result<(), PixlError> {
    check_range("encode.effort", effort as u64, 1, 9)
}

/// The identity matrix stores G, B and R in the codec's three planes; a
/// subsampled plane would be a subsampled primary.
fn check_matrix(matrix: YCbCrMatrix, chroma: Chroma) -> Result<(), PixlError> {
    if matrix == YCbCrMatrix::Identity && chroma != Chroma::Yuv444 {
        return Err(PixlError::invalid(
            "encode.matrix",
            "the identity matrix puts G, B and R in the codec's planes, and subsampling one would subsample a primary — set encode.chroma to Chroma::Yuv444, or name a Y/Cb/Cr matrix",
        ));
    }
    Ok(())
}

/// aom's `iq` tuning turns on chroma delta quantisation, and aom refuses
/// that beside lossless coding — at the encode, after the pixel work. Said
/// here, for `validate` and the sink.
pub(crate) fn check_lossless_tune(lossless: bool, tune: AvifTune) -> Result<(), PixlError> {
    if lossless && tune == AvifTune::Iq {
        return Err(PixlError::invalid(
            "encode.tune",
            "aom's iq tuning turns on chroma delta quantisation, which aom does not allow with lossless coding — set encode.tune to AvifTune::Psnr or AvifTune::Ssim (a lossless file is the same picture under either)",
        ));
    }
    Ok(())
}

/// Why a grid takes no alpha, for `validate` (a stated channel count) and
/// the sink (the buffer it is handed).
pub(crate) const GRID_ALPHA: &str = "an AVIF grid is written from three channels: libheif stores a tile's alpha as an auxiliary image of the tile, which readers other than libheif do not look for, so the picture would open opaque — set pixel.channels to 3, or encode.tiling to AvifTiling::Single";

/// A grid's columns and rows for a picture of `width × height`.
pub(crate) fn avif_grid(width: u32, height: u32, tile: u32) -> (u32, u32) {
    (width.div_ceil(tile), height.div_ceil(tile))
}

/// What `tiling` requires of the picture it is asked to write, checked as
/// soon as the output's size and channel count are known and again by the
/// sink. `validate` has already held `tile` to its range.
pub(crate) fn check_avif_tiling(
    tiling: AvifTiling,
    chroma: Chroma,
    width: u32,
    height: u32,
    channels: u8,
) -> Result<(), PixlError> {
    match tiling {
        AvifTiling::Single => {
            let pixels = width as u64 * height as u64;
            if pixels > AVIF_SINGLE_MAX_PIXELS || width.max(height) > AVIF_SINGLE_MAX_SIDE {
                return Err(PixlError::invalid(
                    "encode.tiling",
                    format!(
                        "{width}x{height} ({:.1} MP) as one AV1 image is past what decoders take by default ({} pixels, {AVIF_SINGLE_MAX_SIDE} on a side) — set encode.tiling to AvifTiling::Grid {{ tile }}",
                        pixels as f64 / 1e6,
                        AVIF_SINGLE_MAX_PIXELS
                    ),
                ));
            }
        }
        AvifTiling::Grid { tile } => {
            if channels == 4 {
                return Err(PixlError::invalid("encode.tiling", GRID_ALPHA));
            }
            let (columns, rows) = avif_grid(width, height, tile);
            if columns > AVIF_GRID_MAX_COUNT || rows > AVIF_GRID_MAX_COUNT {
                return Err(PixlError::invalid(
                    "encode.tiling.tile",
                    format!(
                        "{width}x{height} in tiles of {tile} is {columns} columns by {rows} rows, and a grid holds at most {AVIF_GRID_MAX_COUNT} of each — name a tile of at least {}",
                        width.max(height).div_ceil(AVIF_GRID_MAX_COUNT)
                    ),
                ));
            }
            let odd_width = chroma != Chroma::Yuv444 && !width.is_multiple_of(2);
            let odd_height = chroma == Chroma::Yuv420 && !height.is_multiple_of(2);
            if odd_width || odd_height {
                return Err(PixlError::invalid(
                    "encode.tiling",
                    format!(
                        "a grid of {chroma:?} tiles needs an even {} (MIAF), and the picture is {width}x{height} — crop or resize it by a pixel, set encode.chroma to Chroma::Yuv444, or set encode.tiling to AvifTiling::Single",
                        match (odd_width, odd_height) {
                            (true, true) => "width and height",
                            (true, false) => "width",
                            _ => "height",
                        }
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn check_bit_depth(encoder: &str, bit_depth: u8) -> Result<(), PixlError> {
    if !matches!(bit_depth, 8 | 10 | 12) {
        return Err(PixlError::invalid(
            "encode.bit_depth",
            format!("{encoder} takes 8, 10 or 12 bits per channel, got {bit_depth}"),
        ));
    }
    Ok(())
}

impl ConvertRequest {
    /// Whether `inspect` outputs something in place of the picture: every
    /// inspection but `Beside`, whose output is the picture itself.
    pub(crate) fn replaces_picture(&self) -> bool {
        self.inspect
            .as_ref()
            .is_some_and(|i| !matches!(i, Inspect::Beside { .. }))
    }

    /// Whether the output is one grey plane in place of the picture
    /// ([`Inspect::is_plane`]).
    pub(crate) fn outputs_plane(&self) -> bool {
        self.inspect.as_ref().is_some_and(Inspect::is_plane)
    }

    /// The `pixel.channels` the picture's channel step applies: the
    /// request's, except under an inspection whose output is one plane,
    /// where it describes the plane and the grade runs on the picture as
    /// decoded. `GradeInput` and `Beside` honour it (0.21.0, E61).
    pub(crate) fn picture_channels(&self) -> Option<u8> {
        self.pixel.channels.filter(|_| !self.outputs_plane())
    }

    /// Reject anything self-contradictory before a single byte is read.
    pub(crate) fn validate(&self) -> Result<(), PixlError> {
        if let Some(l) = &self.limits {
            l.validate("limits")?;
        }
        self.validate_encoder_params()?;
        self.validate_geometry()?;
        // The measure's own knobs and domain first: they are about the
        // request alone, and a Scene frame measured in its encoded domain
        // is refused by `measure.domain` before the Scene sink's depth is
        // ever considered.
        self.validate_measure()?;
        // RAW first: a mosaic has its own reasons for refusing pixel work, and
        // they are more useful to a caller than the generic bitstream message.
        self.validate_raw_mode()?;
        self.validate_decode_reduce()?;
        self.validate_master_cache()?;
        self.validate_pairing()?;
        // The master refuses the explicit HDR fields by name: said before
        // their own checks, so a caller hears which layer to use.
        self.validate_master()?;
        self.validate_dcp()?;
        self.validate_upscaler()?;
        self.validate_enhance()?;
        self.validate_gain_map()?;
        // A map is written only beside an sdr rendition: said first, so a
        // request without one hears that rather than about hdr.
        self.validate_gain_map_encode()?;
        self.validate_log_spaces()?;
        self.validate_hdr()?;
        self.validate_sdr()?;
        self.validate_grade()?;
        self.validate_threads()?;
        self.validate_framing()?;
        self.validate_lens()?;
        self.validate_retouch()?;
        self.validate_output_sharpen()?;
        self.validate_sessions()
    }

    /// Every model the request runs, with the field that names it: what a
    /// `ModelSession` in `sessions` can serve.
    fn model_uses(&self) -> Vec<(&crate::ai::ModelRef, String)> {
        let mut uses = Vec::new();
        if self.resampler == Resampler::Ai
            && let Some(u) = &self.upscaler
        {
            uses.push((&u.model, "upscaler.model".to_string()));
        }
        for (i, step) in self.enhance.iter().flatten().enumerate() {
            match step {
                EnhanceStep::Model(m) => uses.push((&m.model, format!("enhance[{i}].model"))),
                EnhanceStep::Upscale(u) => uses.push((&u.model, format!("enhance[{i}].model"))),
                EnhanceStep::JpegReconstruct(_) => {}
            }
        }
        for (j, step) in self.retouch.iter().flat_map(|r| &r.steps).enumerate() {
            if let crate::retouch::RetouchStep::Remove(r) = step {
                uses.push((&r.model.model, format!("retouch.steps[{j}].model.model")));
            }
        }
        if let Some(RawMode::Scene {
            mosaic_denoise,
            demosaic,
            ..
        }) = &self.raw
        {
            if let Some(md) = mosaic_denoise {
                uses.push((&md.model.model, "raw.mosaic_denoise.model".to_string()));
            }
            if let crate::raw::demosaic_model::SceneDemosaic::Model(dm) = demosaic {
                uses.push((&dm.model, "raw.demosaic.model".to_string()));
            }
        }
        uses
    }

    /// The master cache (Pass 76). Making one (`Encode::MasterCache`) runs
    /// what lies before the seam, so every field past it is the render's
    /// and refused here by name. Rendering from one
    /// (`InputFormat::MasterCache`) needs the master it holds.
    fn validate_master_cache(&self) -> Result<(), PixlError> {
        let making = matches!(self.encode, Encode::MasterCache { .. });
        let from_cache = self.input == InputFormat::MasterCache;
        if !making && !from_cache {
            return Ok(());
        }
        if !matches!(self.color, ColorPolicy::Master { .. }) {
            return Err(PixlError::invalid(
                "color",
                "a master cache holds the master, which ColorPolicy::Master makes and renders — set it",
            ));
        }
        if making && from_cache {
            return Err(PixlError::invalid(
                "input",
                "a master cache is made from the original, not from another cache",
            ));
        }
        if from_cache && self.resampler == Resampler::Ai {
            return Err(PixlError::invalid(
                "resampler",
                "the AI resampler takes decoded integer pixels, and a master cache holds the master as floats — resize with a kernel",
            ));
        }
        if !making {
            return Ok(());
        }
        if self.metadata != MetadataPolicy::preserve_all() {
            return Err(PixlError::invalid(
                "metadata",
                "a master cache keeps every block of the original, and the render's policy chooses — set MetadataPolicy::preserve_all()",
            ));
        }
        let framing = self.framing.as_ref();
        for (past, field) in [
            (self.grade.is_some(), "grade"),
            (self.retouch.is_some(), "retouch"),
            (self.region.is_some(), "region"),
            (self.resize != Resize::None, "resize"),
            (self.upscaler.is_some(), "upscaler"),
            (self.overlays.is_some(), "overlays"),
            (self.output_sharpen.is_some(), "output_sharpen"),
            (self.inspect.is_some(), "inspect"),
            (self.measure.is_some(), "measure"),
            (self.sdr.is_some(), "sdr"),
            (self.dither != Dither::None, "dither"),
            (
                framing.is_some_and(|f| f.rotate_degrees != 0.0),
                "framing.rotate_degrees",
            ),
            (framing.is_some_and(|f| f.crop.is_some()), "framing.crop"),
            (
                framing.is_some_and(|f| f.transform.is_some()),
                "framing.transform",
            ),
            (
                framing.is_some_and(|f| f.outside.is_some()),
                "framing.outside",
            ),
        ] {
            if past {
                return Err(PixlError::invalid(
                    field,
                    format!(
                        "a master cache holds the frame before {field} runs, which is the render's: make the cache without it, and send it with the render from the cache"
                    ),
                ));
            }
        }
        Ok(())
    }

    /// A DCP's tables and tone curve (E21): where they can run, before a
    /// byte is read.
    fn validate_dcp(&self) -> Result<(), PixlError> {
        let (dcp, scene) = match &self.raw {
            Some(RawMode::Scene {
                colour: CameraColour::Dcp(d),
                ..
            }) => (d, true),
            Some(RawMode::Develop {
                colour: CameraColour::Dcp(d),
                ..
            }) => (d, false),
            _ => return Ok(()),
        };
        if !scene && dcp.has_tables() {
            return Err(PixlError::invalid(
                "raw.colour",
                "a DCP's HueSatMap, LookTable and tone curve run in RawMode::Scene's develop — use RawMode::Scene, or state the profile with its tables and tone curve left out",
            ));
        }
        if dcp.tone_curve.is_none() {
            return Ok(());
        }
        match &self.color {
            ColorPolicy::Master { headroom: true, .. } => Err(PixlError::invalid(
                "raw.colour.tone_curve",
                "a DCP's tone curve ends at white, and this master holds light above it (headroom: true) — leave the tone curve out, or set headroom to false",
            )),
            ColorPolicy::Master { look, .. }
                if *look != crate::raw::look::RawLook::Colorimetric =>
            {
                Err(PixlError::invalid(
                    "color.look",
                    "the DCP brings its own tone curve, and PIXL's look has another — use RawLook::Colorimetric with it, or leave the DCP's tone curve out",
                ))
            }
            ColorPolicy::Master { .. } => Ok(()),
            _ => Err(PixlError::invalid(
                "raw.colour.tone_curve",
                "a DCP's tone curve renders the master, where the look runs — use ColorPolicy::Master, or leave the tone curve out",
            )),
        }
    }

    /// `ColorPolicy::Master`: its own numbers, and every explicit HDR field
    /// and path it replaces or cannot take, each refused by name.
    fn validate_master(&self) -> Result<(), PixlError> {
        let ColorPolicy::Master {
            headroom,
            peak,
            ceiling,
            reach,
            look,
            float: _,
            companion,
        } = &self.color
        else {
            return Ok(());
        };
        let top = crate::color::master::MAX_NITS;
        let white = crate::color::master::WHITE_NITS;
        if let MasterPeak::Nits(n) = peak
            && !(*n > 0.0 && *n <= top)
        {
            return Err(PixlError::invalid(
                "color.peak",
                format!("must be a luminance in cd/m² above 0 and at most {top}, got {n}"),
            ));
        }
        match (headroom, ceiling) {
            (true, None) => {
                return Err(PixlError::invalid(
                    "color.ceiling",
                    "with headroom on the master is held to a ceiling — set it to Ceiling::Peak (the picture's own), Ceiling::Nits or Ceiling::Display",
                ));
            }
            (false, Some(_)) => {
                return Err(PixlError::invalid(
                    "color.ceiling",
                    "with headroom off nothing is written above white, so there is no ceiling — set it to None",
                ));
            }
            (true, Some(Ceiling::Nits(n))) if !(*n >= white && *n <= top) => {
                return Err(PixlError::invalid(
                    "color.ceiling",
                    format!(
                        "must be a luminance in cd/m² from the master's white ({white}) to {top}, got {n}"
                    ),
                ));
            }
            (
                true,
                Some(Ceiling::Display {
                    white_nits,
                    peak_nits,
                }),
            ) => {
                if !(white_nits.is_finite() && *white_nits > 0.0) {
                    return Err(PixlError::invalid(
                        "color.ceiling.white_nits",
                        format!(
                            "must be the display's SDR white in cd/m², above 0, got {white_nits}"
                        ),
                    ));
                }
                if !(peak_nits.is_finite() && peak_nits > white_nits) {
                    return Err(PixlError::invalid(
                        "color.ceiling.peak_nits",
                        format!(
                            "must be the display's peak in cd/m², above its white ({white_nits}): a display with no headroom shows SDR, so turn headroom off — got {peak_nits}"
                        ),
                    ));
                }
                let c = crate::color::master::ceiling_nits(
                    Ceiling::Display {
                        white_nits: *white_nits,
                        peak_nits: *peak_nits,
                    },
                    white,
                );
                // Refused unless at or below the top; a NaN ceiling too.
                if !matches!(
                    c.partial_cmp(&top),
                    Some(std::cmp::Ordering::Less | std::cmp::Ordering::Equal)
                ) {
                    return Err(PixlError::invalid(
                        "color.ceiling",
                        format!(
                            "a display's ceiling is the master's white ({white}) times its headroom ({peak_nits} / {white_nits}), {c} cd/m², past {top}"
                        ),
                    ));
                }
            }
            _ => {}
        }
        if let crate::raw::look::RawLook::Pixl { version } = look {
            crate::raw::look::Look::version(*version)?;
        }
        if let MasterReach::Stated(r) = reach
            && !(*r >= 1.0 && *r <= 64.0)
        {
            return Err(PixlError::invalid(
                "color.reach",
                format!("must be a reach from 1 (the picture fits) to 64, got {r}"),
            ));
        }
        if let Some(c) = companion {
            if c.longest_side == 0 {
                return Err(PixlError::invalid(
                    "color.companion.longest_side",
                    "must be the companion's longest side in pixels, at least 1, got 0",
                ));
            }
            if c.resampler == Resampler::Ai {
                return Err(PixlError::invalid(
                    "color.companion.resampler",
                    "the companion is resampled from the master's floats with a kernel — name one (not Ai)",
                ));
            }
            if self.replaces_picture() {
                return Err(PixlError::invalid(
                    "color.companion",
                    "an inspection plane is not the picture, so there is no SDR rendition of it — set the companion to None",
                ));
            }
            if matches!(self.encode, Encode::MasterCache { .. }) {
                return Err(PixlError::invalid(
                    "color.companion",
                    "a master cache holds the frame before the render, and the companion is the render's — ask for it with the render from the cache",
                ));
            }
            if self.region.is_some() && *reach == MasterReach::Measured {
                return Err(PixlError::invalid(
                    "color.reach",
                    "a region shows part of the picture, so it cannot measure the picture's gamut reach, which the SDR companion's gamut step needs — state it (MasterReach::Stated, the preview's figure from MasterReport::gamut)",
                ));
            }
        }
        if self.region.is_some() && *peak == MasterPeak::Measured {
            return Err(PixlError::invalid(
                "color.peak",
                "a region shows part of the picture, so it cannot measure the picture's peak — state it (MasterPeak::Nits, the preview's measured figure), so the region renders as the whole does",
            ));
        }
        // A region with a measured reach is refused where a gamut step runs,
        // which the plan knows (`lib.rs`, after the colour plan).
        let explicit = [
            (
                self.hdr.is_some(),
                "hdr",
                "the master's white and peak are built in",
            ),
            (
                self.sdr.is_some(),
                "sdr",
                "the master renders its own SDR output",
            ),
            (
                self.gain_map.is_some(),
                "gain_map",
                "the master applies a gain-map file at its own full headroom",
            ),
            (
                self.encode.gain_map().is_some(),
                "encode.gain_map",
                "the master writes its own gain map with headroom on",
            ),
        ];
        for (present, field, why) in explicit {
            if present {
                return Err(PixlError::invalid(
                    field,
                    format!(
                        "{why} — set {field} to None, or use an explicit policy instead of the master"
                    ),
                ));
            }
        }
        if matches!(self.encode, Encode::Dng { .. } | Encode::LinearDng { .. }) {
            return Err(PixlError::invalid(
                "color",
                "a DNG holds a mosaic or a linear frame, not the master's output — use an explicit policy",
            ));
        }
        if let (
            true,
            Encode::Avif {
                tiling: AvifTiling::Grid { .. },
                ..
            },
        ) = (headroom, &self.encode)
        {
            return Err(PixlError::invalid(
                "encode.tiling",
                "with headroom on the master writes a gain map beside its base, and a grid carries none — set encode.tiling to AvifTiling::Single",
            ));
        }
        if self.resampler == Resampler::Ai {
            return Err(PixlError::invalid(
                "resampler",
                "the upscaling model reads display-referred pixels, and the master is linear light above white — upscale in a conversion of its own",
            ));
        }
        // An inspection plane is not the master's output, and carries no
        // description (`inspect` wants the metadata stripped).
        if !self.metadata.icc && !self.replaces_picture() {
            return Err(PixlError::invalid(
                "metadata.icc",
                "the master's output is Display P3 or PQ, and only its colour description says so — keep metadata.icc",
            ));
        }
        Ok(())
    }

    /// The caller's sessions against the models the request runs.
    fn validate_sessions(&self) -> Result<(), PixlError> {
        crate::ai::session::check(&self.sessions, &self.model_uses())
    }

    /// A lens correction's own numbers, and the combinations it cannot take.
    /// What needs the frame — a map that folds, `Refuse` with pixels outside
    /// — is checked when the frame is known, before a pixel moves.
    fn validate_lens(&self) -> Result<(), PixlError> {
        let Some(lens) = &self.lens else {
            return Ok(());
        };
        let grey = matches!(self.picture_channels(), Some(1) | Some(2));
        lens.validate("lens", grey)?;
        if self.resampler == Resampler::Ai {
            return Err(PixlError::unsupported(
                "lens correction with the ai resampler",
                "the model runs on the uncorrected picture and a lens correction would have to resample around it — correct in one conversion and upscale in a second",
            ));
        }
        Ok(())
    }

    /// Retouching's own numbers, and the combination it cannot take. What
    /// needs the frame (a source outside it) or the channels (red eye on
    /// grey) is checked when those are known, before a pixel moves.
    fn validate_retouch(&self) -> Result<(), PixlError> {
        let Some(retouch) = &self.retouch else {
            return Ok(());
        };
        retouch.validate("retouch")?;
        if self.resampler == Resampler::Ai {
            return Err(PixlError::unsupported(
                "retouch with the ai resampler",
                "the model path runs no float pass to retouch in — retouch in one conversion and upscale in a second",
            ));
        }
        Ok(())
    }

    /// Output sharpening: its numbers, and the combinations with no output-
    /// sized float buffer to sharpen (or where one would be sharpened for
    /// the wrong thing).
    pub(crate) fn validate_output_sharpen(&self) -> Result<(), PixlError> {
        let Some(os) = &self.output_sharpen else {
            return Ok(());
        };
        os.validate(self.pixel.channels)?;
        if self.encode.is_passthrough() {
            return Err(PixlError::unsupported(
                "pixel work on a bitstream copy",
                format!(
                    "{} never decodes pixels — set output_sharpen to None",
                    self.encode.caps().name
                ),
            ));
        }
        for (present, field, why) in [
            (
                self.replaces_picture(),
                "inspect",
                "an inspection outputs a plane, not the picture",
            ),
            (
                self.region.is_some(),
                "region",
                "a region is a 1:1 preview of part of the frame, not the output sharpening is sized for",
            ),
            (
                self.resampler == Resampler::Ai,
                "resampler",
                "the model path runs no float pass to sharpen in; upscale in one conversion and sharpen in a second",
            ),
        ] {
            if present {
                return Err(PixlError::unsupported(
                    "output sharpening",
                    format!("{why} — set {field} or output_sharpen to None"),
                ));
            }
        }
        Ok(())
    }

    /// Whether the request applies a gain map (`GainMapMode::Apply`).
    pub(crate) fn applies_gain_map(&self) -> bool {
        matches!(
            self.gain_map,
            Some(crate::gainmap::GainMapMode::Apply { .. })
        )
    }

    /// `GainMapMode::Apply`'s numbers and what it needs. Whether the source
    /// carries a map at all is known once its bytes are read.
    fn validate_gain_map(&self) -> Result<(), PixlError> {
        let Some(crate::gainmap::GainMapMode::Apply {
            headroom_stops,
            signal,
        }) = &self.gain_map
        else {
            return Ok(());
        };
        if !(headroom_stops.is_finite() && *headroom_stops >= 0.0) {
            return Err(PixlError::invalid(
                "gain_map.headroom_stops",
                format!("must be a display headroom in stops, 0 or more, got {headroom_stops}"),
            ));
        }
        if !signal.is_hdr() {
            return Err(PixlError::invalid(
                "gain_map.signal",
                format!(
                    "the applied rendition is HDR and is described as Rec2100Pq or Rec2100Hlg, not {}",
                    signal.name()
                ),
            ));
        }
        if self.hdr.is_none() {
            return Err(PixlError::invalid(
                "hdr",
                "an applied gain map is linear light with 1.0 = the base's white — set hdr to say what that white is in cd/m² (reference_white_nits), and the peak and limit its HDR output is held to",
            ));
        }
        match &self.color {
            ColorPolicy::Assign { .. } => Err(PixlError::invalid(
                "gain_map",
                "Assign re-tags the file's own pixels, and the applied rendition is PIXL's — read it with GainMapMode::Base to re-tag, or use Preserve",
            )),
            ColorPolicy::Expand { .. } => Err(PixlError::invalid(
                "color",
                "Expand places an SDR source into HDR, and the applied rendition already is HDR — use Preserve (with hdr) to write it, or GainMapMode::Base to expand the base",
            )),
            _ if self.enhance.is_some() => Err(PixlError::invalid(
                "enhance",
                "the enhance chain works on display-referred pixels, and the applied rendition is HDR — enhance the base (GainMapMode::Base) in one conversion",
            )),
            _ => Ok(()),
        }
    }

    /// The SDR rendition: its numbers, its target, the policies that state
    /// an HDR master for it to render, and the outputs it cannot be. Whether
    /// the source really gives an HDR master (a PQ/HLG source under
    /// `Preserve`) is known at plan time.
    fn validate_sdr(&self) -> Result<(), PixlError> {
        let Some(sdr) = &self.sdr else {
            return Ok(());
        };
        if sdr.to.is_hdr() {
            return Err(PixlError::invalid(
                "sdr.to",
                format!(
                    "{} is an HDR space; the rendition is for an SDR display — name an SDR space, or set sdr to None to write the master",
                    sdr.to.name()
                ),
            ));
        }
        for (field, v) in [
            ("sdr.source_peak_nits", sdr.source_peak_nits),
            ("sdr.target_peak_nits", sdr.target_peak_nits),
        ] {
            if !(v > 0.0 && v <= crate::color::hdr::PQ_PEAK_NITS) {
                return Err(PixlError::invalid(
                    field,
                    format!(
                        "must be a positive luminance in cd/m² up to {}, got {v}",
                        crate::color::hdr::PQ_PEAK_NITS
                    ),
                ));
            }
        }
        match &self.color {
            ColorPolicy::Preserve | ColorPolicy::Expand { .. } => {}
            ColorPolicy::Assign { to } if to.is_hdr() => {}
            other => {
                return Err(PixlError::invalid(
                    "sdr",
                    format!(
                        "sdr renders an HDR master, which Preserve or an HDR Assign (with hdr) or Expand states; {} — set sdr to None",
                        match other {
                            ColorPolicy::ToneMap { .. } => "ToneMap already renders for a display",
                            ColorPolicy::ConvertTo { .. } => "ConvertTo produces SDR pixels",
                            _ => "an SDR Assign states SDR pixels",
                        }
                    ),
                ));
            }
        }
        for (present, why) in [
            (
                self.replaces_picture(),
                "an inspection outputs a plane, not the picture",
            ),
            (
                self.resampler == Resampler::Ai,
                "the model path renders no HDR master",
            ),
        ] {
            if present {
                return Err(PixlError::invalid(
                    "sdr",
                    format!("{why} — set sdr to None"),
                ));
            }
        }
        if let Some(g) = &sdr.grade {
            g.validate_at("sdr.grade", self.pixel.channels)?;
            if self.region.is_some() && self.resize != Resize::None {
                return Err(PixlError::invalid(
                    "resize",
                    "a region of an SDR rendition is a 1:1 view of the output its look is placed on — render the region without a resize, or the whole output with it",
                ));
            }
        }
        Ok(())
    }

    /// `encode.gain_map`: its numbers, and the rendition it is the ratio
    /// against.
    fn validate_gain_map_encode(&self) -> Result<(), PixlError> {
        let Some(g) = self.encode.gain_map() else {
            return Ok(());
        };
        g.check()?;
        if self.sdr.is_none() {
            return Err(PixlError::invalid(
                "encode.gain_map",
                "a gain map is the ratio of the HDR master to its SDR rendition, which sdr renders — set sdr, or set encode.gain_map to None",
            ));
        }
        if !self.metadata.icc {
            return Err(PixlError::invalid(
                "metadata.icc",
                "a reader applies the gain map to the base's linear light, and only the base's colour description says how to reach it — keep metadata.icc",
            ));
        }
        if self.pixel.channels.is_some_and(|c| c <= 2) && g.channels == 3 {
            return Err(PixlError::invalid(
                "encode.gain_map.channels",
                "a grey base takes a one-channel map",
            ));
        }
        Ok(())
    }

    /// The measuring knobs, and where a measurement point does not exist.
    fn validate_measure(&self) -> Result<(), PixlError> {
        let Some(m) = &self.measure else {
            return Ok(());
        };
        m.validate()?;
        let no_working = m.at == MeasureAt::Working && self.resampler == Resampler::Ai;
        for (present, why) in [
            (
                self.replaces_picture(),
                "an inspection outputs a plane, and the grade it inspects stops before the picture is finished — measure the written file instead: run Measure on a DecodeFile of it",
            ),
            (
                no_working,
                "the model path hands the model display-referred pixels and has no working buffer — measure at MeasureAt::Output",
            ),
        ] {
            if present {
                return Err(PixlError::invalid("measure.at", why));
            }
        }
        Ok(())
    }

    fn validate_threads(&self) -> Result<(), PixlError> {
        if !(1..=1024).contains(&self.threads) {
            return Err(PixlError::invalid(
                "threads",
                format!("must be 1–1024, got {}", self.threads),
            ));
        }
        Ok(())
    }

    /// Framing, a region and an inspection each change what is output, so each
    /// is refused where no pixels are decoded, and each with the combinations
    /// it cannot honour.
    fn validate_framing(&self) -> Result<(), PixlError> {
        let caps = self.encode.caps();
        let passthrough = self.encode.is_passthrough() || matches!(self.encode, Encode::Dng { .. });
        for (present, field) in [
            (self.framing.is_some(), "framing"),
            (self.region.is_some(), "region"),
            (self.inspect.is_some(), "inspect"),
            (self.overlays.is_some(), "overlays"),
            (self.enhance.is_some(), "enhance"),
            (self.output_sharpen.is_some(), "output_sharpen"),
            (self.measure.is_some(), "measure"),
            (self.sdr.is_some(), "sdr"),
            (self.gain_map.is_some(), "gain_map"),
            (self.lens.is_some(), "lens"),
            (self.retouch.is_some(), "retouch"),
            (self.hdr.is_some(), "hdr"),
        ] {
            if present && passthrough {
                return Err(PixlError::unsupported(
                    "pixel work on a bitstream copy",
                    format!("{} never decodes pixels — set {field} to None", caps.name),
                ));
            }
        }
        if let Some(f) = &self.framing {
            f.validate()?;
            if f.moves() && self.resampler == Resampler::Ai {
                return Err(PixlError::unsupported(
                    "straighten with the ai resampler",
                    "the model runs on the unframed picture and a rotation would resample its output again — straighten in one conversion and upscale in a second",
                ));
            }
        }
        if let Some(r) = &self.region {
            r.validate()?;
            if self.resampler == Resampler::Ai {
                return Err(PixlError::unsupported(
                    "region with the ai resampler",
                    "a region is a preview; upscale the whole picture in a conversion of its own",
                ));
            }
        }
        if let Some(overlays) = &self.overlays {
            if overlays.is_empty() {
                return Err(PixlError::invalid(
                    "overlays",
                    "an empty list composites nothing — set overlays to None",
                ));
            }
            for (i, o) in overlays.iter().enumerate() {
                o.validate(&format!("overlays[{i}]"))?;
            }
            for (present, field, why) in [
                (
                    self.replaces_picture(),
                    "inspect",
                    "an inspection outputs a plane, not the picture an overlay goes on",
                ),
                (
                    self.region.is_some(),
                    "region",
                    "a region is a preview of part of the frame, and an overlay is placed on the whole output",
                ),
                (
                    self.resampler == Resampler::Ai,
                    "resampler",
                    "the model path composites nothing; upscale in one conversion and overlay in a second",
                ),
            ] {
                if present {
                    return Err(PixlError::unsupported(
                        "overlays",
                        format!("{why} — set {field} or overlays to None"),
                    ));
                }
            }
        }
        if let Some(inspect) = &self.inspect {
            match inspect {
                Inspect::GradeInput => return self.validate_grade_input(),
                // The picture under a normal render's rules, and a plane
                // beside it.
                Inspect::Beside { mask, depth: _ } => {
                    self.validate_mask_probe(mask, "inspect.mask")?;
                    if self.resampler == Resampler::Ai {
                        return Err(PixlError::unsupported(
                            "inspect with the ai resampler",
                            "an upscaling model has nothing to say about a mask's plane",
                        ));
                    }
                    return Ok(());
                }
                // A mask's plane is evaluated on the layer's input of the
                // pipeline the request states, whatever its colour policy
                // (E39): it is not colour and gets no description.
                Inspect::LayerMask { .. }
                | Inspect::GroupMask { .. }
                | Inspect::QualifierKey { .. } => {
                    if let Some((probe, _)) = inspect.mask_probe() {
                        self.validate_mask_probe(&probe, "inspect")?;
                    }
                }
                Inspect::GamutWarning {
                    to,
                    intent: _,
                    black_point_compensation: _,
                    scale,
                } => {
                    if !(*scale > 0.0 && scale.is_finite()) {
                        return Err(PixlError::invalid(
                            "inspect.scale",
                            format!("must be a positive ΔE2000, got {scale}"),
                        ));
                    }
                    if to.is_hdr() {
                        return Err(PixlError::invalid(
                            "inspect.to",
                            format!(
                                "{} has no ICC profile to proof against — name an output profile (an Icc, or an SDR space)",
                                to.name()
                            ),
                        ));
                    }
                    // An unreadable profile, or one that is not RGB, grey
                    // or CMYK, before a byte of the source is read.
                    crate::color::cms::proof_target(to)?;
                    let hdr = self.hdr.is_some()
                        || match &self.color {
                            ColorPolicy::Expand { .. } | ColorPolicy::Master { .. } => true,
                            ColorPolicy::ToneMap { to, .. } | ColorPolicy::Assign { to } => {
                                to.is_hdr()
                            }
                            ColorPolicy::Preserve | ColorPolicy::ConvertTo { .. } => false,
                        };
                    if hdr {
                        return Err(PixlError::invalid(
                            "inspect",
                            "Inspect::GamutWarning proofs an SDR picture against an output profile, and this render is HDR (an hdr block, Expand, Master, or an HDR ToneMap or Assign), whose light above white no output profile describes — proof an SDR render (ToneMap or ConvertTo into an SDR space, or Preserve of an SDR source)",
                        ));
                    }
                }
                Inspect::Headroom { stops } => {
                    if !(*stops > 0.0 && stops.is_finite()) {
                        return Err(PixlError::invalid(
                            "inspect.stops",
                            format!("must be a positive number of stops, got {stops}"),
                        ));
                    }
                    let sdr = match &self.color {
                        ColorPolicy::ConvertTo { .. } => true,
                        ColorPolicy::ToneMap { to, .. } | ColorPolicy::Assign { to } => {
                            !to.is_hdr()
                        }
                        ColorPolicy::Preserve
                        | ColorPolicy::Expand { .. }
                        | ColorPolicy::Master { .. } => false,
                    };
                    if sdr {
                        return Err(PixlError::invalid(
                            "color",
                            "Inspect::Headroom measures PQ/HLG pixels, and this policy produces SDR ones — use Preserve or an HDR Assign of a PQ/HLG source with hdr, Expand, or a ToneMap into Rec2100Pq/Rec2100Hlg",
                        ));
                    }
                }
            }
            if self.metadata != MetadataPolicy::strip_all() {
                return Err(PixlError::invalid(
                    "metadata",
                    "an inspection plane carries none of the picture's metadata — set metadata to MetadataPolicy::strip_all()",
                ));
            }
            if self.dither != Dither::None {
                return Err(PixlError::invalid(
                    "dither",
                    "an inspection plane is rounded plainly — set dither to Dither::None",
                ));
            }
            if !matches!(self.pixel.channels, None | Some(1)) {
                return Err(PixlError::invalid(
                    "pixel.channels",
                    "an inspection plane has one channel — set pixel.channels to None or Some(1)",
                ));
            }
            if !caps.channels.is_empty() && !caps.channels.contains(&1) {
                return Err(PixlError::unsupported(
                    "coverage plane into this sink",
                    format!(
                        "{} cannot take one channel — use PNG, TIFF, JPEG or JXL",
                        caps.name
                    ),
                ));
            }
            if self.resampler == Resampler::Ai {
                return Err(PixlError::unsupported(
                    "inspect with the ai resampler",
                    "an upscaling model has nothing to say about an inspection plane",
                ));
            }
        }
        Ok(())
    }

    /// A grade's plane an inspection names ([`MaskProbe`]): a grade, the
    /// layer, its mask (`LayerMask`), and a qualifier at that count
    /// (`QualifierKey`); a group past the layer's count is refused here too.
    /// Each by `field` and the probe's own field under it. Never on the GPU,
    /// which runs no masks or qualifiers.
    fn validate_mask_probe(&self, probe: &MaskProbe, field: &str) -> Result<(), PixlError> {
        let Some(grade) = &self.grade else {
            return Err(PixlError::invalid(
                field,
                "there is no grade, so there are no masks to inspect — set inspect to None",
            ));
        };
        let layer = probe.layer();
        let Some(l) = grade.layers.get(layer as usize) else {
            return Err(PixlError::invalid(
                &format!("{field}.layer"),
                format!(
                    "the grade has {} layer(s), so there is no layer {layer}",
                    grade.layers.len()
                ),
            ));
        };
        // Groups at a stage's top level (a group holds no group), and
        // qualifiers anywhere, a group's own in their place: the order the
        // run counts them in.
        let ops = || l.stages.iter().flat_map(|s| s.ops.iter());
        let groups = ops()
            .filter(|op| matches!(op, GradeOp::Masked { .. }))
            .count();
        let qualifiers = ops()
            .flat_map(|op| match op {
                GradeOp::Masked { ops, .. } => ops.iter().collect::<Vec<_>>(),
                other => vec![other],
            })
            .filter(|op| matches!(op, GradeOp::Qualifier { .. }))
            .count();
        match *probe {
            MaskProbe::LayerMask { .. } if l.mask.is_none() => Err(PixlError::invalid(
                field,
                format!("grade.layers[{layer}] has no mask to inspect"),
            )),
            MaskProbe::GroupMask { group, .. } if group as usize >= groups => {
                Err(PixlError::invalid(
                    &format!("{field}.group"),
                    format!(
                        "grade.layers[{layer}] has {groups} masked group(s), so there is no group {group}"
                    ),
                ))
            }
            MaskProbe::QualifierKey { qualifier, .. } if qualifier as usize >= qualifiers => {
                Err(PixlError::invalid(
                    &format!("{field}.qualifier"),
                    format!(
                        "grade.layers[{layer}] has {qualifiers} qualifier(s), so there is no qualifier {qualifier}"
                    ),
                ))
            }
            _ => Ok(()),
        }
    }

    /// `Inspect::GradeInput` (Pass 116b): the frame a `GpuFrame` uploads is the
    /// grade's input, so nothing that runs from the grade on may be asked
    /// for, and the output is that buffer as floats. Each is refused by
    /// `inspect`, naming the field to clear.
    fn validate_grade_input(&self) -> Result<(), PixlError> {
        let refuse = |why: &str| {
            Err(PixlError::invalid(
                "inspect",
                format!("Inspect::GradeInput outputs the grade's input, so {why}"),
            ))
        };
        if !matches!(
            self.encode,
            Encode::Pixels {
                sample: PixelSample::F16 | PixelSample::F32
            }
        ) {
            return refuse(
                "it is written as floats — set encode to Encode::Pixels { sample: F16 or F32 }",
            );
        }
        if self.pixel.depth != Some(Depth::F32) {
            return refuse("it is never rounded — set pixel.depth to Some(Depth::F32)");
        }
        if !matches!(self.pixel.channels, None | Some(3) | Some(4)) {
            return refuse(
                "a GpuFrame is RGB or RGBA — set pixel.channels to None, Some(3) or Some(4)",
            );
        }
        for (present, field) in [
            (self.grade.is_some(), "grade"),
            (self.framing.is_some(), "framing"),
            (self.resize != Resize::None, "resize"),
            (self.region.is_some(), "region"),
            (self.overlays.is_some(), "overlays"),
            (self.output_sharpen.is_some(), "output_sharpen"),
            (self.sdr.is_some(), "sdr"),
            (self.measure.is_some(), "measure"),
            (self.upscaler.is_some(), "upscaler"),
        ] {
            if present {
                return refuse(&format!(
                    "{field} runs at or after the grade — set {field} to None (or Resize::None)"
                ));
            }
        }
        if self.dither != Dither::None {
            return refuse("nothing is rounded — set dither to Dither::None");
        }
        let icc_only = MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        };
        if self.metadata != icc_only {
            return refuse(
                "the frame carries none of the file's metadata, only its profile — set metadata to icc alone (strip_all() with icc: true)",
            );
        }
        Ok(())
    }

    /// A log space (E73: `AcesCct`, `DavinciIntermediate`, `PixlLog`) is a
    /// grading space: a grade stage, a blend, a mask's keying space and a
    /// stated colour take one. No file is written in it and no source is
    /// described by it, so a colour policy's `to` and `sdr.to` refuse it.
    fn validate_log_spaces(&self) -> Result<(), PixlError> {
        let refuse = |field: &str, to: &ColorSpaceRef| {
            Err(PixlError::invalid(
                field,
                format!(
                    "{} is a log grading space, for a grade stage, a blend or a mask (GradeSpace::Encoded), and no file is written in it — name a space a file can carry (Srgb, DisplayP3, Rec2020, PixlRgb, …)",
                    to.name()
                ),
            ))
        };
        match &self.color {
            ColorPolicy::Assign { to }
            | ColorPolicy::ConvertTo { to, .. }
            | ColorPolicy::ToneMap { to, .. }
            | ColorPolicy::Expand { to, .. }
                if to.is_log() =>
            {
                return refuse("color.to", to);
            }
            _ => {}
        }
        if let Some(sdr) = &self.sdr
            && sdr.to.is_log()
        {
            return refuse("sdr.to", &sdr.to);
        }
        Ok(())
    }

    /// Everything about HDR that can be checked before a byte is read: an
    /// `hdr` block beside a policy that states its own luminances refused,
    /// an `Expand` whose numbers and target make sense, and no policy that
    /// would put PQ/HLG pixels into a sink that cannot say so. Whether a
    /// staying-HDR picture needs (float work) or accepts (no float work)
    /// a stated `hdr` is the lowering's, which probes the source.
    fn validate_hdr(&self) -> Result<(), PixlError> {
        let caps = self.encode.caps();
        // A plane inspection is not refused here: the sink is still given the
        // picture, and the sink node refuses PQ/HLG it cannot signal, by
        // `signal`.
        let plane = self.outputs_plane();
        let hdr_sink = |what: &str| -> Result<(), PixlError> {
            // Under `sdr` the master is rendered for SDR and never written.
            if caps.hdr_capable || plane || self.sdr.is_some() {
                Ok(())
            } else {
                Err(PixlError::unsupported(
                    "hdr output into this sink",
                    format!(
                        "{what} produces PQ/HLG pixels, and {} has no way to say so — use JXL, AVIF or PNG",
                        caps.name
                    ),
                ))
            }
        };
        if let Some(h) = &self.hdr {
            // A stated `hdr` on a staying-HDR picture (`Preserve`, or an
            // `Assign` to Rec2100Pq/Rec2100Hlg) is accepted whether or not
            // float work runs: its numbers are the output signal's
            // (`hdr_stay` in the convert lowering), and float work without
            // it is refused there. Validation has no source, so the
            // SDR-source refusal also lives in the lowering, which probes:
            // the policy match below still refuses `hdr` beside a policy
            // that states its own luminances, here.
            h.check()?;
            match &self.color {
                ColorPolicy::Preserve => {}
                ColorPolicy::Assign { to } if to.is_hdr() => {}
                // An applied gain map is linear light relative to the base's
                // white, and a tone map needs that white in nits.
                ColorPolicy::ToneMap { .. } if self.applies_gain_map() => {}
                other => {
                    return Err(PixlError::invalid(
                        "hdr",
                        format!(
                            "HdrWorking applies under ColorPolicy::Preserve or an Assign to Rec2100Pq/Rec2100Hlg; {} states its own luminances — set hdr to None",
                            match other {
                                ColorPolicy::ToneMap { .. } => "ToneMap",
                                ColorPolicy::Expand { .. } => "Expand",
                                ColorPolicy::ConvertTo { .. } => "ConvertTo",
                                _ => "an SDR Assign",
                            }
                        ),
                    ));
                }
            }
        }
        match &self.color {
            ColorPolicy::ConvertTo { to, .. } if to.is_hdr() => Err(PixlError::unsupported(
                "convert into an HDR space",
                format!(
                    "{} has no ICC profile to convert into — use ColorPolicy::Expand for an SDR source, or Preserve / Assign / ToneMap for a PQ/HLG one",
                    to.name()
                ),
            )),
            ColorPolicy::Assign { to } if to.is_hdr() => hdr_sink("assigning an HDR space"),
            ColorPolicy::ToneMap { to, .. } if to.is_hdr() => {
                hdr_sink("tone mapping into an HDR space")
            }
            ColorPolicy::Expand {
                to,
                operator,
                peak_nits,
                limit,
            } => {
                if !to.is_hdr() {
                    return Err(PixlError::invalid(
                        "color.to",
                        format!(
                            "Expand places an SDR source into an HDR space, and {} is not one — set it to Rec2100Pq or Rec2100Hlg, or use ConvertTo",
                            to.name()
                        ),
                    ));
                }
                if !(*peak_nits > 0.0 && *peak_nits <= crate::color::hdr::PQ_PEAK_NITS) {
                    return Err(PixlError::invalid(
                        "color.peak_nits",
                        format!(
                            "must be a positive luminance in cd/m² up to {}, got {peak_nits}",
                            crate::color::hdr::PQ_PEAK_NITS
                        ),
                    ));
                }
                if let ExpandOperator::Linear { sdr_white_nits } = operator
                    && !(*sdr_white_nits > 0.0 && sdr_white_nits.is_finite())
                {
                    return Err(PixlError::invalid(
                        "color.operator.sdr_white_nits",
                        format!("must be a positive luminance in cd/m², got {sdr_white_nits}"),
                    ));
                }
                limit.check("color.limit", *peak_nits)?;
                hdr_sink("Expand")
            }
            _ => Ok(()),
        }
    }

    /// Every knob on the grade that can be checked without pixels or a file,
    /// plus the one pairing that no plan can rescue. Composed after the
    /// upscaler check so a build without the model feature still says so first.
    fn validate_grade(&self) -> Result<(), PixlError> {
        let Some(grade) = &self.grade else {
            return Ok(());
        };
        if self.resampler == Resampler::Ai {
            return Err(PixlError::unsupported(
                "grade with the ai resampler",
                "the model wants display-referred sRGB and the grade wants the working space; run the upscale as one conversion and the grade as a second",
            ));
        }
        // The stated `pixel.channels` is the channel count the grade sees
        // (the channel stage runs first), so channel-dependent refusals
        // name the op here. The one exception is LogWheels' unequal
        // components on grey, which the grade node refuses — it alone
        // knows whether the picture is grey without a stated count.
        grade.validate(self.pixel.channels)
    }

    /// `Resampler::Ai` and `upscaler` go together, and every knob on the model
    /// reference has to make sense before a 70 MB model is loaded to find out.
    /// The enhance chain's shape: not empty, a reconstruction only first and
    /// only from a JPEG, every number in its range, and none of the
    /// combinations it cannot honour. What the file itself decides (whether
    /// `chroma` is needed) is checked when the file is read.
    fn validate_enhance(&self) -> Result<(), PixlError> {
        let Some(steps) = &self.enhance else {
            return Ok(());
        };
        if steps.is_empty() {
            return Err(PixlError::invalid(
                "enhance",
                "an empty chain does nothing — set enhance to None",
            ));
        }
        let mut runtime: Option<&str> = None;
        for (i, step) in steps.iter().enumerate() {
            let field = format!("enhance[{i}]");
            let model = match step {
                EnhanceStep::JpegReconstruct(_) => None,
                EnhanceStep::Model(e) => Some(&e.model),
                EnhanceStep::Upscale(u) => Some(&u.model),
            };
            if let Some(model) = model {
                crate::ai::one_runtime(model, &mut runtime, &format!("{field}.model"))?;
            }
            match step {
                EnhanceStep::Model(e) => e.validate(&field)?,
                EnhanceStep::Upscale(u) => {
                    u.model.validate(&format!("{field}.model"))?;
                    u.model_space
                        .encoded_only(&format!("{field}.model_space"), "an upscaler")?;
                    u.input.validate(&format!("{field}.input"))?;
                    u.output.validate(&format!("{field}.output"))?;
                    u.tiling.validate(&format!("{field}.tiling"))?;
                    if !matches!(u.scale, 2..=4) {
                        return Err(PixlError::invalid(
                            &format!("{field}.scale"),
                            format!(
                                "super-resolution models are trained at 2, 3 or 4; got {}",
                                u.scale
                            ),
                        ));
                    }
                    if u.then.is_some() {
                        return Err(PixlError::invalid(
                            &format!("{field}.then"),
                            "a chain step keeps the model's own size; the request's resize takes it anywhere else — set then to None",
                        ));
                    }
                    if u.alpha == AlphaUpscale::Resample(Resampler::Ai) {
                        return Err(PixlError::invalid(
                            &format!("{field}.alpha"),
                            "alpha goes through the model with AlphaUpscale::Model, or through an ordinary kernel",
                        ));
                    }
                }
                EnhanceStep::JpegReconstruct(_) => {}
            }
            match step {
                EnhanceStep::JpegReconstruct(j) => {
                    if i != 0 {
                        return Err(PixlError::invalid(
                            &field,
                            "JpegReconstruct reads the file in place of the decoder, so it must be the first step",
                        ));
                    }
                    // A render from a master cache states the original's
                    // chain, and the cache holds it to it.
                    if !matches!(self.input, InputFormat::Jpeg | InputFormat::MasterCache) {
                        return Err(PixlError::invalid(
                            &field,
                            format!(
                                "JpegReconstruct rebuilds a JPEG from its DCT coefficients; input is {:?}",
                                self.input
                            ),
                        ));
                    }
                    if j.iterations > 1000 {
                        return Err(PixlError::invalid(
                            &format!("{field}.iterations"),
                            format!("must be 0–1000, got {}", j.iterations),
                        ));
                    }
                    if !(j.second_order.is_finite() && j.second_order >= 0.0) {
                        return Err(PixlError::invalid(
                            &format!("{field}.second_order"),
                            format!("must be a finite weight ≥ 0, got {}", j.second_order),
                        ));
                    }
                    if !(j.fidelity.is_finite() && j.fidelity >= 0.0) {
                        return Err(PixlError::invalid(
                            &format!("{field}.fidelity"),
                            format!("must be a finite weight ≥ 0, got {}", j.fidelity),
                        ));
                    }
                    if let Some(ChromaUpsample::LumaGuided { radius, epsilon }) = j.chroma {
                        if !(1..=256).contains(&radius) {
                            return Err(PixlError::invalid(
                                &format!("{field}.chroma.radius"),
                                format!("must be 1–256 chroma samples, got {radius}"),
                            ));
                        }
                        if !(epsilon.is_finite() && epsilon > 0.0) {
                            return Err(PixlError::invalid(
                                &format!("{field}.chroma.epsilon"),
                                format!("must be a finite number above 0, got {epsilon}"),
                            ));
                        }
                    }
                }
                EnhanceStep::Model(_) | EnhanceStep::Upscale(_) => {}
            }
        }
        if self.resampler == Resampler::Ai {
            return Err(PixlError::unsupported(
                "enhance with the ai resampler",
                "the model path takes decoded integer pixels, not the chain's output — run the two as separate conversions",
            ));
        }
        Ok(())
    }

    fn validate_upscaler(&self) -> Result<(), PixlError> {
        if self.resampler != Resampler::Ai {
            if self.upscaler.is_some() {
                return Err(PixlError::invalid(
                    "upscaler",
                    format!(
                        "a model reference only applies with Resampler::Ai, but resampler is {:?}",
                        self.resampler
                    ),
                ));
            }
            return Ok(());
        }

        let Some(up) = &self.upscaler else {
            return Err(PixlError::invalid(
                "upscaler",
                "Resampler::Ai needs an UpscalerRef naming the model and who runs it",
            ));
        };
        if self.resize == Resize::None {
            return Err(PixlError::invalid(
                "resize",
                "Resampler::Ai needs a resize; with Resize::None there is nothing to upscale",
            ));
        }
        up.model.validate("upscaler.model")?;
        up.model_space
            .encoded_only("upscaler.model_space", "an upscaler")?;
        up.input.validate("upscaler.input")?;
        up.output.validate("upscaler.output")?;
        up.tiling.validate("upscaler.tiling")?;
        if !matches!(up.scale, 2..=4) {
            return Err(PixlError::invalid(
                "upscaler.scale",
                format!(
                    "super-resolution models are trained at 2, 3 or 4; got {}",
                    up.scale
                ),
            ));
        }
        if up.then == Some(Resampler::Ai) {
            return Err(PixlError::invalid(
                "upscaler.then",
                "the kernel after the model pass must be an ordinary resampler, not Ai",
            ));
        }
        if up.alpha == AlphaUpscale::Resample(Resampler::Ai) {
            return Err(PixlError::invalid(
                "upscaler.alpha",
                "alpha goes through the model with AlphaUpscale::Model, or through an ordinary kernel",
            ));
        }
        if let Resize::Scale { factor } = self.resize
            && up.then.is_none()
            && (factor - up.scale as f32).abs() > 1e-6
        {
            return Err(PixlError::invalid(
                "upscaler.then",
                format!(
                    "the model produces ×{} but resize asks for ×{factor}; name a kernel in upscaler.then to resample the model's output, or ask for exactly ×{}",
                    up.scale, up.scale
                ),
            ));
        }
        Ok(())
    }

    /// Per-encoder numeric ranges.
    fn validate_encoder_params(&self) -> Result<(), PixlError> {
        crate::encode::available(&self.encode)?;
        match &self.encode {
            Encode::JxlLossy {
                distance,
                effort,
                threads,
            } => {
                check_effort(*effort)?;
                check_range("encode.threads", *threads as u64, 1, 1024)?;
                if !(0.0..=25.0).contains(distance) || distance.is_nan() {
                    return Err(PixlError::invalid(
                        "encode.distance",
                        format!("must be 0.0–25.0, got {distance}"),
                    ));
                }
            }
            Encode::JxlLossless { effort, threads } | Encode::JxlJpegRepack { effort, threads } => {
                check_effort(*effort)?;
                check_range("encode.threads", *threads as u64, 1, 1024)?;
            }
            Encode::MasterCache { effort, threads } => {
                check_effort(*effort)?;
                check_range("encode.threads", *threads as u64, 1, 1024)?;
            }
            Encode::JpegFromJxl | Encode::Png { .. } | Encode::Tiff { .. } => {}
            Encode::Jpeg { quality, .. } => check_range("encode.quality", *quality as u64, 1, 100)?,
            Encode::Avif {
                quality,
                bit_depth,
                speed,
                chroma,
                matrix,
                threads,
                tiling,
                gain_map,
                lossless,
                tune,
            } => {
                check_range("encode.quality", *quality as u64, 1, 100)?;
                check_bit_depth("AVIF", *bit_depth)?;
                check_lossless_tune(*lossless, *tune)?;
                // libheif's aom plug-in takes 0–9 and refuses 10.
                check_range("encode.speed", *speed as u64, 0, 9)?;
                check_range("encode.threads", *threads as u64, 1, 64)?;
                check_matrix(*matrix, *chroma)?;
                if let AvifTiling::Grid { tile } = *tiling {
                    check_range("encode.tiling.tile", tile as u64, 64, AVIF_TILE_MAX as u64)?;
                    if *chroma != Chroma::Yuv444 && !tile.is_multiple_of(2) {
                        return Err(PixlError::invalid(
                            "encode.tiling.tile",
                            format!(
                                "a tile of {tile} pixels cannot hold subsampled chroma: MIAF requires an even tile size at {chroma:?} chroma — name an even one, or set encode.chroma to Chroma::Yuv444"
                            ),
                        ));
                    }
                    if gain_map.is_some() {
                        return Err(PixlError::invalid(
                            "encode.tiling",
                            "a gain map beside a grid is not written: the map's `tmap` item would derive from the grid item, which PIXL does not build — set encode.tiling to AvifTiling::Single, or leave the gain map out",
                        ));
                    }
                    if self.pixel.channels == Some(4) {
                        return Err(PixlError::invalid("encode.tiling", GRID_ALPHA));
                    }
                }
            }
            Encode::WebP {
                quality, method, ..
            } => {
                check_range("encode.quality", *quality as u64, 1, 100)?;
                check_range("encode.method", *method as u64, 0, 6)?;
            }
            Encode::Dng {
                predictor,
                compression,
                ..
            } => {
                check_range("encode.predictor", *predictor as u64, 1, 7)?;
                if let DngCompression::JxlLossless { effort, interleave } = compression {
                    // From 2: a mosaic tile is one 16-bit channel, which
                    // libjxl 0.11.2's effort-1 lossless encoder corrupts
                    // memory on (src/encode/jxl.rs).
                    check_range("encode.compression.effort", *effort as u64, 2, 9)?;
                    // The frame's own repeat is checked by the writer.
                    check_range("encode.compression.interleave", *interleave as u64, 1, 8)?;
                }
            }
            Encode::LinearDng { compression } => {
                let needs = match compression {
                    LinearDngCompression::Uncompressed => None,
                    LinearDngCompression::Lossless { predictor } => {
                        check_range("encode.compression.predictor", *predictor as u64, 1, 7)?;
                        Some(Depth::Sixteen)
                    }
                    LinearDngCompression::Deflate => Some(Depth::F32),
                };
                if let (Some(needs), Some(d)) = (needs, self.pixel.depth)
                    && d != needs
                {
                    return Err(PixlError::invalid(
                        "encode.compression",
                        format!(
                            "{compression:?} stores {needs:?} samples, and pixel.depth asks for {d:?}"
                        ),
                    ));
                }
                // The output's description must be linear light in primaries
                // a ColorMatrix can state; a policy that names its target
                // is checked here, Preserve when the frame is described.
                let target = match &self.color {
                    ColorPolicy::ConvertTo { to, .. } | ColorPolicy::Assign { to } => Some(to),
                    ColorPolicy::ToneMap { to, .. } | ColorPolicy::Expand { to, .. } => Some(to),
                    ColorPolicy::Preserve | ColorPolicy::Master { .. } => None,
                };
                if let Some(to) = target {
                    let linear_pixlrgb = matches!(to, ColorSpaceRef::LinearPixlRgb);
                    if (!linear_pixlrgb
                        && crate::dng::write::linear_primaries(to.cicp(), None).is_none())
                        || matches!(
                            self.color,
                            ColorPolicy::ToneMap { .. } | ColorPolicy::Expand { .. }
                        )
                    {
                        return Err(PixlError::invalid(
                            "color",
                            format!(
                                "a linear DNG holds linear light in primaries its ColorMatrix1 states, and {} is not that — convert to ColorSpaceRef::LinearSrgb or LinearPixlRgb, or keep a linear PixlRGB frame (RawMode::Scene) with ColorPolicy::Preserve",
                                to.name()
                            ),
                        ));
                    }
                }
            }
            Encode::Pixels { sample } => {
                // No container: the report is the only place the colour
                // description exists, so it must be kept, and nothing may
                // be written to a path it cannot follow.
                if !matches!(self.sink, Sink::Bytes) {
                    return Err(PixlError::invalid(
                        "sink",
                        "Encode::Pixels writes no container, so a file would outlive its colour description — use Sink::Bytes and read the description from ConvertReport::pixels",
                    ));
                }
                if !self.metadata.icc {
                    return Err(PixlError::invalid(
                        "metadata.icc",
                        "Encode::Pixels carries its colour description in the report, and nowhere else — set metadata.icc to true",
                    ));
                }
                if let Some(d) = self.pixel.depth
                    && d != sample.depth()
                {
                    return Err(PixlError::invalid(
                        "encode.sample",
                        format!(
                            "{sample:?} is stored from a {:?} buffer, and pixel.depth asks for {d:?}",
                            sample.depth()
                        ),
                    ));
                }
            }
        }
        Ok(())
    }

    fn validate_geometry(&self) -> Result<(), PixlError> {
        match self.resize {
            Resize::None => {}
            Resize::Exact { width, height } => {
                if width == 0 || height == 0 {
                    return Err(PixlError::invalid(
                        "resize",
                        format!("target dimensions must be non-zero, got {width}x{height}"),
                    ));
                }
                if let Some(max) = self.encode.caps().max_dimension
                    && (width > max || height > max)
                {
                    return Err(PixlError::unsupported(
                        "resize beyond encoder limit",
                        format!(
                            "{} cannot exceed {max} pixels on a side, got {width}x{height}",
                            self.encode.name()
                        ),
                    ));
                }
            }
            Resize::Scale { factor } => {
                if !factor.is_finite() || factor <= 0.0 {
                    return Err(PixlError::invalid(
                        "resize.factor",
                        format!("must be a positive finite number, got {factor}"),
                    ));
                }
            }
        }

        if let Some(c) = self.pixel.channels {
            if !(1..=4).contains(&c) {
                return Err(PixlError::invalid(
                    "pixel.channels",
                    format!("must be 1–4, got {c}"),
                ));
            }
            let caps = self.encode.caps();
            if !caps.channels.is_empty() && !caps.channels.contains(&c) {
                return Err(PixlError::unsupported(
                    "channel count for encoder",
                    format!(
                        "{} takes {:?} channels, but pixel.channels asks for {c}",
                        caps.name, caps.channels
                    ),
                ));
            }
        }

        if self.pixel.depth == Some(Depth::F32) && self.dither != Dither::None {
            return Err(PixlError::invalid(
                "dither",
                "pixel.depth is F32, which nothing rounds into — there is nothing to dither; set dither to Dither::None",
            ));
        }
        if self.pixel.depth == Some(Depth::Eight) {
            let pixlrgb_target = match &self.color {
                ColorPolicy::ConvertTo { to, .. }
                | ColorPolicy::Assign { to }
                | ColorPolicy::ToneMap { to, .. }
                | ColorPolicy::Expand { to, .. } => match to {
                    ColorSpaceRef::PixlRgb | ColorSpaceRef::LinearPixlRgb => true,
                    ColorSpaceRef::Icc(bytes) => crate::color::cms::is_pixlrgb(bytes),
                    _ => false,
                },
                ColorPolicy::Preserve => matches!(self.raw, Some(RawMode::Scene { .. })),
                ColorPolicy::Master { .. } => false,
            };
            if pixlrgb_target {
                return Err(PixlError::invalid(
                    "pixel.depth",
                    "PixlRGB's 8-bit steps are 1.4 ΔE2000 on a smooth gradient, so PIXL writes it at 10 bits or more — set pixel.depth to Some(Depth::Sixteen)",
                ));
            }
        }
        if let Some(d) = self.pixel.depth {
            let caps = self.encode.caps();
            if !caps.depths.contains(&d) {
                return Err(PixlError::unsupported(
                    "depth for encoder",
                    format!(
                        "{} takes {:?}, but pixel.depth asks for {d:?}",
                        caps.name, caps.depths
                    ),
                ));
            }
        }
        Ok(())
    }

    /// Input format against encoder: the bitstream-copying encoders each accept
    /// exactly one input and no pixel work at all.
    fn validate_pairing(&self) -> Result<(), PixlError> {
        let caps = self.encode.caps();

        match caps.requires_input {
            Some(required) if self.input != required => {
                return Err(PixlError::unsupported(
                    "input format for encoder",
                    format!(
                        "{} requires a {} source, got {}",
                        caps.name,
                        required.name(),
                        self.input.name()
                    ),
                ));
            }
            // An encoder with no input requirement still cannot take a mosaic
            // without being told how to develop it; validate_raw_mode covers that.
            _ => {}
        }

        if self.encode.is_passthrough() {
            if self.resize != Resize::None || self.pixel != PixelSpec::keep() {
                return Err(PixlError::unsupported(
                    "pixel work on a bitstream copy",
                    format!(
                        "{} copies a bitstream and never decodes pixels — set resize to None and pixel to PixelSpec::keep()",
                        caps.name
                    ),
                ));
            }
            if self.color != ColorPolicy::Preserve {
                return Err(PixlError::unsupported(
                    "colour conversion on a bitstream copy",
                    format!(
                        "{} reproduces its source exactly and cannot transform colour — set color to ColorPolicy::Preserve",
                        caps.name
                    ),
                ));
            }
            if self.grade.is_some() {
                return Err(PixlError::unsupported(
                    "grade on a bitstream copy",
                    format!(
                        "{} copies a bitstream and never decodes pixels — set grade to None",
                        caps.name
                    ),
                ));
            }
            if self.dither != Dither::None {
                return Err(PixlError::unsupported(
                    "dither on a bitstream copy",
                    format!("{} never quantises — set dither to Dither::None", caps.name),
                ));
            }
        }
        Ok(())
    }

    /// A reduced decode (OBS-1) is libjpeg-turbo's: a JPEG source, or a
    /// camera format's JPEG preview. Every path that decodes otherwise, or
    /// reads the JPEG's bitstream itself, is refused here by `decode_reduce`;
    /// what only the file can say (a lossless JPEG, a DNG, a bitmap preview)
    /// is refused by the same field at the decode, before a pixel is made.
    fn validate_decode_reduce(&self) -> Result<(), PixlError> {
        let Some(reduce) = self.decode_reduce else {
            return Ok(());
        };
        let field = "decode_reduce";
        let d = reduce.denominator();
        match (self.input, &self.raw) {
            (InputFormat::Jpeg, _) | (InputFormat::Raw, Some(RawMode::EmbeddedPreview)) => {}
            (InputFormat::Raw, _) => {
                return Err(PixlError::invalid(
                    field,
                    format!(
                        "a reduced decode (1/{d}) is libjpeg-turbo's, for a RAW's embedded JPEG preview only: a RAW is developed from its photosites at full size (RawResolution names a smaller develop) — set raw to RawMode::EmbeddedPreview, or decode_reduce to None"
                    ),
                ));
            }
            (input, _) => {
                return Err(PixlError::invalid(
                    field,
                    format!(
                        "a reduced decode (1/{d}) is libjpeg-turbo's scaled IDCT, for a JPEG source or a RAW's embedded JPEG preview, but input is {} — set decode_reduce to None",
                        input.name()
                    ),
                ));
            }
        }
        match self.encode {
            Encode::JxlJpegRepack { .. } | Encode::JpegFromJxl | Encode::Dng { .. } => {
                return Err(PixlError::invalid(
                    field,
                    format!(
                        "{} copies the source's bitstream and decodes no pixel — set decode_reduce to None",
                        self.encode.name()
                    ),
                ));
            }
            Encode::MasterCache { .. } => {
                return Err(PixlError::invalid(
                    field,
                    "a master cache holds the full-size master, and a reduced decode would make it from a smaller frame — set decode_reduce to None",
                ));
            }
            _ => {}
        }
        if let Some([EnhanceStep::JpegReconstruct(_), ..]) = self.enhance.as_deref() {
            return Err(PixlError::invalid(
                field,
                "enhance[0] (JpegReconstruct) reads the JPEG's coefficients at full size in place of the decoder — set decode_reduce to None, or drop the reconstruction",
            ));
        }
        // The map is stored against the full-size base; applied to a reduced
        // one it would be resampled to a frame it was not made for. A
        // thumbnail of an UltraHDR JPEG reads its base (GainMapMode::Base).
        if self.applies_gain_map() {
            return Err(PixlError::invalid(
                field,
                format!(
                    "GainMapMode::Apply reads the gain map against the full-size base, and a reduced decode (1/{d}) makes a smaller one — set decode_reduce to None, or gain_map to GainMapMode::Base"
                ),
            ));
        }
        Ok(())
    }

    fn validate_raw_mode(&self) -> Result<(), PixlError> {
        let is_dng = matches!(self.encode, Encode::Dng { .. });

        // A render from a master cache states the original's raw mode, and
        // the cache holds it to it.
        if self.input == InputFormat::MasterCache {
            if let Some(mode) = &self.raw {
                mode.check()?;
            }
            return Ok(());
        }

        if self.input != InputFormat::Raw {
            if self.raw.is_some() {
                return Err(PixlError::invalid(
                    "raw",
                    format!(
                        "a raw mode only applies to a RAW source, but input is {}",
                        self.input.name()
                    ),
                ));
            }
            return Ok(());
        }

        if is_dng {
            // A DNG is a container rewrite: the mosaic is copied, never developed.
            if self.raw.is_some() {
                return Err(PixlError::invalid(
                    "raw",
                    "writing a DNG copies the sensor mosaic rather than developing it — set raw to None",
                ));
            }
            if self.resize != Resize::None {
                return Err(PixlError::unsupported(
                    "resize on RAW",
                    "a Bayer mosaic cannot be resampled — set resize to None",
                ));
            }
            if self.pixel != PixelSpec::keep() {
                return Err(PixlError::unsupported(
                    "pixel conversion on RAW",
                    "a Bayer mosaic has no channel or depth conversion — set pixel to PixelSpec::keep()",
                ));
            }
            if self.grade.is_some() {
                return Err(PixlError::unsupported(
                    "grade on RAW → DNG",
                    "a DNG carries the sensor mosaic, which cannot be graded — set grade to None, or develop the RAW into a pixel format instead",
                ));
            }
            return Ok(());
        }

        let Some(mode) = &self.raw else {
            return Err(PixlError::invalid(
                "raw",
                format!(
                    "a RAW source cannot become {} without a raw mode — set RawMode::Develop, RawMode::Scene or RawMode::EmbeddedPreview",
                    self.encode.name()
                ),
            ));
        };

        mode.check()?;
        if let RawMode::Develop {
            calibrate: false, ..
        } = mode
        {
            // Without the matrix the frame is camera RGB, which is no colour
            // space: a policy that converts it would have to guess what it
            // converts from, and Preserve would write the format's assumed
            // sRGB over it. Only the caller can say what to call it.
            if !matches!(self.color, ColorPolicy::Assign { .. }) {
                return Err(PixlError::invalid(
                    "raw.calibrate",
                    "without calibrate the developed frame is the camera's own RGB, which is no colour space — set calibrate to true, or use ColorPolicy::Assign to state what the output is to be called",
                ));
            }
        }
        if matches!(mode, RawMode::Scene { .. })
            && self.pixel.depth.is_none()
            && !self.encode.caps().depths.contains(&Depth::F32)
        {
            return Err(PixlError::invalid(
                "pixel.depth",
                "a RawMode::Scene frame is 32-bit float linear, and this sink has no float mode — name pixel.depth for the output",
            ));
        }
        if matches!(mode, RawMode::Scene { .. }) {
            // A scene-linear frame is exactly what a model trained on
            // display-encoded pixels must not be fed, and a step in an
            // encoded space clips its input to 0..1 — which would throw
            // away the headroom the develop exists to keep. A Model step
            // shown ModelSpace::PixlRgb states the curve its linear samples
            // go through (Pass 137), so a chain of those alone runs.
            if self.resampler == Resampler::Ai {
                return Err(PixlError::invalid(
                    "resampler",
                    "a RawMode::Scene frame is scene-linear and unbounded, which no upscaling model takes — develop with RawMode::Develop, or resize with a kernel",
                ));
            }
            let steps = self.enhance.as_deref().unwrap_or(&[]);
            if let Some(field) = crate::enhance::unbounded_refused_by(steps, 0) {
                return Err(PixlError::invalid(
                    &field,
                    "a RawMode::Scene frame is scene-linear and unbounded, and only a Model step shown ModelSpace::PixlRgb takes it (a step in an encoded space clips its input to 0..1) — develop with RawMode::Develop, or remove the step",
                ));
            }
        }
        Ok(())
    }
}

impl RawMode {
    /// The mode's own numbers and toggles, before a byte is read; every
    /// call that develops a RAW (`convert`, `analyze`, `segment`) runs it.
    pub(crate) fn check(&self) -> Result<(), PixlError> {
        match self {
            RawMode::Develop {
                demosaic: false,
                resolution: RawResolution::Cell | RawResolution::Binned { .. },
                ..
            } => Err(PixlError::invalid(
                "raw.resolution",
                "a cell or block develop is a demosaic of its own (each colour the mean of its photosites in the cell or block), and demosaic is off — set demosaic to true, or resolution to RawResolution::Full",
            )),
            RawMode::Develop {
                colour, resolution, ..
            } => {
                resolution.check()?;
                colour.check("raw.colour")
            }
            RawMode::EmbeddedPreview => Ok(()),
            RawMode::Scene {
                white_balance,
                denoise,
                colour,
                mosaic_denoise,
                resolution,
                demosaic,
                ..
            } => {
                resolution.check()?;
                if let crate::raw::demosaic_model::SceneDemosaic::Model(dm) = demosaic {
                    if *resolution != RawResolution::Full {
                        return Err(PixlError::invalid(
                            "raw.demosaic",
                            format!(
                                "a learned demosaic makes one pixel per photosite, and {resolution:?} makes none — use RawResolution::Full, or SceneDemosaic::Classic"
                            ),
                        ));
                    }
                    dm.validate("raw.demosaic")?;
                }
                if matches!(demosaic, crate::raw::demosaic_model::SceneDemosaic::Ahd)
                    && *resolution != RawResolution::Full
                {
                    return Err(PixlError::invalid(
                        "raw.demosaic",
                        format!(
                            "AHD makes one pixel per photosite, and {resolution:?} makes none — use RawResolution::Full, or SceneDemosaic::Classic"
                        ),
                    ));
                }
                colour.check("raw.colour")?;
                if let RawWhiteBalance::Stated {
                    temperature_kelvin,
                    tint,
                } = white_balance
                {
                    crate::color::grade::within(
                        "raw.white_balance.temperature_kelvin",
                        *temperature_kelvin,
                        1667.0,
                        25000.0,
                    )?;
                    crate::color::grade::within("raw.white_balance.tint", *tint, -0.1, 0.1)?;
                }
                if let Some(d) = denoise {
                    d.check("raw.denoise", false)?;
                }
                if let Some(md) = mosaic_denoise {
                    md.validate("raw.mosaic_denoise")?;
                }
                Ok(())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::ColorPolicy;

    fn base(input: InputFormat, encode: Encode) -> ConvertRequest {
        ConvertRequest {
            source: Source::Bytes(Vec::new()),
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
            compression: PngCompression::Balanced,
            filter: PngFilter::Adaptive,
        }
    }

    #[cfg_attr(
        not(all(feature = "jpeg", feature = "jxl")),
        ignore = "needs jpeg and jxl"
    )]
    #[test]
    fn jxl_threads_are_validated_like_every_other_encoder_threads() {
        // 0 used to encode single-threaded in silence and u32::MAX reached
        // libjxl's thread-runner creation; both now name encode.threads.
        let variants = [
            Encode::JxlLossy {
                distance: 1.0,
                effort: 7,
                threads: 0,
            },
            Encode::JxlLossless {
                effort: 7,
                threads: 0,
            },
            Encode::JxlJpegRepack {
                effort: 7,
                threads: 0,
            },
        ];
        for encode in variants {
            for threads in [0u32, 1025, u32::MAX] {
                let bad = match &encode {
                    Encode::JxlLossy {
                        distance, effort, ..
                    } => Encode::JxlLossy {
                        distance: *distance,
                        effort: *effort,
                        threads,
                    },
                    Encode::JxlLossless { effort, .. } => Encode::JxlLossless {
                        effort: *effort,
                        threads,
                    },
                    Encode::JxlJpegRepack { effort, .. } => Encode::JxlJpegRepack {
                        effort: *effort,
                        threads,
                    },
                    _ => unreachable!(),
                };
                let req = base(InputFormat::Png, bad);
                assert!(
                    matches!(
                        req.validate_encoder_params(),
                        Err(PixlError::InvalidRequest { ref field, .. })
                            if field == "encode.threads"
                    ),
                    "threads {threads} must name encode.threads"
                );
                let good = match &req.encode {
                    Encode::JxlLossy {
                        distance, effort, ..
                    } => Encode::JxlLossy {
                        distance: *distance,
                        effort: *effort,
                        threads: 1024,
                    },
                    Encode::JxlLossless { effort, .. } => Encode::JxlLossless {
                        effort: *effort,
                        threads: 1024,
                    },
                    Encode::JxlJpegRepack { effort, .. } => Encode::JxlJpegRepack {
                        effort: *effort,
                        threads: 1024,
                    },
                    _ => unreachable!(),
                };
                assert!(
                    base(InputFormat::Png, good)
                        .validate_encoder_params()
                        .is_ok()
                );
            }
        }
    }

    #[test]
    fn a_raw_source_needs_a_raw_mode_to_become_pixels() {
        let mut req = base(InputFormat::Raw, png());
        assert!(matches!(
            req.validate(),
            Err(PixlError::InvalidRequest { ref field, .. }) if field == "raw"
        ));
        req.raw = Some(RawMode::EmbeddedPreview);
        assert!(req.validate().is_ok());
    }

    #[test]
    fn a_raw_mode_on_a_non_raw_source_is_a_contradiction() {
        let mut req = base(InputFormat::Jpeg, png());
        req.raw = Some(RawMode::EmbeddedPreview);
        assert!(matches!(
            req.validate(),
            Err(PixlError::InvalidRequest { ref field, .. }) if field == "raw"
        ));
    }

    #[cfg_attr(
        not(all(feature = "jpeg", feature = "jxl")),
        ignore = "needs jpeg and jxl"
    )]
    #[test]
    fn bitstream_copies_refuse_pixel_and_colour_work() {
        let mut req = base(InputFormat::Jxl, Encode::JpegFromJxl);
        assert!(req.validate().is_ok());

        req.resize = Resize::Scale { factor: 2.0 };
        assert!(req.validate().is_err());

        req.resize = Resize::None;
        req.color = ColorPolicy::Assign {
            to: crate::color::ColorSpaceRef::Srgb,
        };
        assert!(req.validate().is_err());
    }

    #[cfg_attr(
        not(all(feature = "jpeg", feature = "jxl")),
        ignore = "needs jpeg and jxl"
    )]
    #[test]
    fn each_bitstream_copy_names_the_input_it_needs() {
        let req = base(InputFormat::Png, Encode::JpegFromJxl);
        let err = req.validate().unwrap_err();
        match err {
            PixlError::Unsupported { detail, .. } => {
                assert!(
                    detail.contains("jxl"),
                    "should name the needed input: {detail}"
                );
            }
            other => panic!("expected Unsupported, got {other:?}"),
        }
    }

    #[test]
    fn the_capability_table_rejects_impossible_pixel_specs() {
        // WebP is 8-bit only.
        let mut req = base(
            InputFormat::Png,
            Encode::WebP {
                quality: 80,
                lossless: false,
                method: 4,
            },
        );
        req.pixel = PixelSpec {
            depth: Some(Depth::Sixteen),
            channels: None,
        };
        assert!(req.validate().is_err());

        // JPEG takes 1 or 3 channels, never 4.
        let mut req = base(
            InputFormat::Png,
            Encode::Jpeg {
                quality: 90,
                subsampling: Subsampling::Yuv420,
                optimize: true,
                gain_map: None,
            },
        );
        req.pixel = PixelSpec {
            depth: None,
            channels: Some(4),
        };
        assert!(req.validate().is_err());
    }

    #[cfg_attr(not(feature = "webp"), ignore = "needs webp")]
    #[test]
    fn webp_refuses_a_target_beyond_its_dimension_limit() {
        let mut req = base(
            InputFormat::Png,
            Encode::WebP {
                quality: 80,
                lossless: false,
                method: 4,
            },
        );
        req.resize = Resize::Exact {
            width: 20000,
            height: 100,
        };
        assert!(matches!(req.validate(), Err(PixlError::Unsupported { .. })));
    }

    #[test]
    #[cfg(feature = "libheif")]
    fn encoder_parameter_ranges_name_the_field_that_is_wrong() {
        let req = base(
            InputFormat::Png,
            Encode::Avif {
                quality: 80,
                lossless: false,
                bit_depth: 11,
                chroma: Chroma::Yuv420,
                speed: 6,
                matrix: YCbCrMatrix::Bt709,
                gain_map: None,
                threads: 4,
                tune: AvifTune::Ssim,
                tiling: AvifTiling::Single,
            },
        );
        match req.validate().unwrap_err() {
            PixlError::InvalidRequest { field, .. } => assert_eq!(field, "encode.bit_depth"),
            other => panic!("expected InvalidRequest, got {other:?}"),
        }
    }

    #[test]
    fn dng_still_refuses_a_non_raw_source_and_mosaic_pixel_work() {
        let req = base(InputFormat::Jpeg, dng());
        assert!(req.validate().is_err());

        let mut req = base(InputFormat::Raw, dng());
        assert!(req.validate().is_ok());
        req.resize = Resize::Scale { factor: 2.0 };
        assert!(req.validate().is_err());
    }

    fn dng() -> Encode {
        Encode::Dng {
            compression: DngCompression::Lossless,
            embed_original: false,
            preview: true,
            thumbnail: true,
            crop: DngCrop::Best,
            apply_scaling: false,
            predictor: 1,
            index: 0,
        }
    }

    fn upscaler() -> UpscalerRef {
        use crate::ai::*;
        use crate::color::grade::Rgb;
        let tensor = |name: &str| TensorSpec {
            name: name.into(),
            layout: TensorLayout::Nchw,
            order: ChannelOrder::Rgb,
            element: TensorElement::F32,
            mean: Rgb {
                r: 0.0,
                g: 0.0,
                b: 0.0,
            },
            std: Rgb {
                r: 1.0,
                g: 1.0,
                b: 1.0,
            },
        };
        UpscalerRef {
            model: ModelRef::Onnx(OnnxModel {
                model_path: "model.onnx".into(),
                runtime_library: "libonnxruntime.dylib".into(),
                provider: ExecutionProvider::Cpu,
                session: SessionSpec {
                    threads: 4,
                    optimisation: GraphOptimisation::All,
                    deterministic: true,
                    intra_op_spinning: false,
                    cpu_arena: true,
                    dimensions: Vec::new(),
                },
            }),
            model_space: ModelSpace::Srgb,
            input: tensor("input"),
            output: tensor("output"),
            scale: 2,
            tiling: ModelInput::Dynamic {
                tile: 256,
                overlap: 16,
                multiple: 2,
            },
            then: None,
            alpha: AlphaUpscale::Resample(Resampler::Lanczos3),
        }
    }

    #[test]
    fn a_model_reference_without_the_ai_resampler_is_a_contradiction() {
        let mut req = base(InputFormat::Png, png());
        req.upscaler = Some(upscaler());
        assert!(matches!(
            req.validate(),
            Err(PixlError::InvalidRequest { ref field, .. }) if field == "upscaler"
        ));
    }

    #[cfg(feature = "enhance")]
    #[test]
    fn every_upscaler_knob_is_checked_before_any_model_is_loaded() {
        let mut req = base(InputFormat::Png, png());
        req.resampler = Resampler::Ai;
        req.resize = Resize::Scale { factor: 2.0 };
        req.upscaler = Some(upscaler());
        assert!(req.validate().is_ok());

        let field_of = |req: &ConvertRequest| match req.validate() {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("expected InvalidRequest, got {other:?}"),
        };

        let mut r = req.clone();
        r.resize = Resize::None;
        assert_eq!(field_of(&r), "resize");

        let mut r = req.clone();
        r.upscaler.as_mut().unwrap().scale = 5;
        assert_eq!(field_of(&r), "upscaler.scale");

        let mut r = req.clone();
        r.upscaler.as_mut().unwrap().tiling = crate::ai::ModelInput::Dynamic {
            tile: 256,
            overlap: 128,
            multiple: 2,
        };
        assert_eq!(field_of(&r), "upscaler.tiling.overlap");

        let mut r = req.clone();
        if let crate::ai::ModelRef::Onnx(m) = &mut r.upscaler.as_mut().unwrap().model {
            m.session.threads = 0;
        }
        assert_eq!(field_of(&r), "upscaler.model.session.threads");

        let mut r = req.clone();
        r.upscaler.as_mut().unwrap().tiling = crate::ai::ModelInput::Dynamic {
            tile: 256,
            overlap: 16,
            multiple: 0,
        };
        assert_eq!(field_of(&r), "upscaler.tiling.multiple");

        let mut r = req.clone();
        r.upscaler.as_mut().unwrap().input.std.g = 0.0;
        assert_eq!(field_of(&r), "upscaler.input.std.g");

        let mut r = req.clone();
        r.upscaler.as_mut().unwrap().output.name.clear();
        assert_eq!(field_of(&r), "upscaler.output.name");

        let mut r = req.clone();
        if let crate::ai::ModelRef::Onnx(m) = &mut r.upscaler.as_mut().unwrap().model {
            m.model_path.clear();
        }
        assert_eq!(field_of(&r), "upscaler.model.model_path");

        // ×1.7 from a ×2 model needs a kernel to finish the job.
        let mut r = req.clone();
        r.resize = Resize::Scale { factor: 1.7 };
        assert_eq!(field_of(&r), "upscaler.then");
        r.upscaler.as_mut().unwrap().then = Some(Resampler::Lanczos3);
        assert!(r.validate().is_ok());
    }

    #[cfg(not(feature = "gpu"))]
    #[test]
    fn without_the_gpu_feature_no_session_opens() {
        let opened = crate::gpu::GpuSession::open(crate::gpu::GpuSpec {
            backend: crate::gpu::GpuBackend::Metal,
            adapter: crate::gpu::GpuAdapter::HighPerformance,
        });
        assert!(matches!(opened, Err(PixlError::NotImplemented { .. })));
    }

    #[test]
    fn grade_input_is_refused_with_anything_from_the_grade_on() {
        let pixels_f32 = Encode::Pixels {
            sample: PixelSample::F32,
        };
        let mut r = base(InputFormat::Png, pixels_f32);
        r.inspect = Some(Inspect::GradeInput);
        r.metadata = MetadataPolicy {
            icc: true,
            ..MetadataPolicy::strip_all()
        };
        r.pixel = PixelSpec {
            depth: Some(Depth::F32),
            channels: None,
        };
        assert!(r.validate().is_ok(), "{:?}", r.validate());
        let field = |r: &ConvertRequest| match r.validate() {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("expected a refusal, got {other:?}"),
        };
        let mut eight = r.clone();
        eight.encode = Encode::Pixels {
            sample: PixelSample::U8,
        };
        eight.pixel.depth = Some(Depth::Eight);
        assert_eq!(field(&eight), "inspect");
        let mut grey = r.clone();
        grey.pixel.channels = Some(1);
        assert_eq!(field(&grey), "inspect");
        let mut expanded = r.clone();
        expanded.pixel.channels = Some(3);
        assert!(expanded.validate().is_ok());
        let mut resized = r.clone();
        resized.resize = Resize::Scale { factor: 0.5 };
        assert_eq!(field(&resized), "inspect");
        let mut kept = r.clone();
        kept.metadata = MetadataPolicy::preserve_all();
        assert_eq!(field(&kept), "inspect");
    }
}
