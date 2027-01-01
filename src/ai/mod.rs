//! Caller-supplied models: what every model kind shares.
//!
//! A model is something the **caller** selects and describes, exactly like
//! every other knob in a request: a runtime of the caller's own, or the file,
//! the ONNX Runtime library, the execution provider and its options, the
//! session's threads and graph optimisation; and how the model's tensors are
//! laid out and scaled. PIXL
//! never probes hardware, never picks a model and never falls back to a
//! kernel when the model cannot run, nor to the CPU when the named execution
//! provider does not register — each is an error, reported as one. Which
//! nodes a registered provider runs is ONNX Runtime's: those it cannot run
//! go to the CPU provider, and [`ModelRan`] names the provider asked for.
//!
//! * The request types here ([`ModelRef`], [`TensorSpec`], [`ModelInput`],
//!   [`ModelSpace`]) are always compiled, so a request can be written and
//!   validated in a build without the runtime.
//! * [`tiling`] cuts an image into the windows a model can take and blends
//!   the results back; it is model-agnostic and tested without one.
//! * [`port`] is the door a client's own runtime comes through (Port A,
//!   docs/engine/model-ports.md); `runtime` checks a model against its
//!   description and runs it, whoever's it is; `onnx` (behind the `enhance`
//!   feature, and nothing else is) loads ONNX Runtime and builds a session
//!   exactly as described.
//!
//! Pixels reach a model as interleaved RGB `f32` in the space the caller
//! named ([`ModelSpace`]): `0..=1` in an encoded space, `−1..=1` through a
//! [`ModelEncoding`]'s curve from linear PixlRGB. [`pack`] turns that into
//! the tensor the [`TensorSpec`] describes and [`unpack`] turns the answer
//! back.

pub mod benchmark;
pub mod clip_bpe;
pub mod concept;
pub mod embedding;
pub mod faces;
pub(crate) mod frame;
pub(crate) mod grid;
pub mod inpaint;
#[cfg(feature = "enhance")]
pub(crate) mod onnx;
pub mod port;
pub mod prompt;
pub mod segment;
pub mod session;
pub mod tiling;

pub(crate) mod runtime;

use crate::color::grade::Rgb;
use crate::error::PixlError;
use crate::request::ExecutionProvider;

/// Which model a feature runs, and who runs it. Always the caller's: PIXL
/// ships none and picks none.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ModelRef {
    /// An ONNX file on ONNX Runtime. Loaded for the call, or a
    /// `ModelSession` of the caller's; `NotImplemented` in a build without
    /// the `enhance` feature.
    Onnx(OnnxModel),
    /// A model on the client's own runtime ([`port::ModelRuntime`]), in every
    /// build. The runtime crosses beside the request, as the
    /// `ModelSession::client` of this id and version in `sessions` (or
    /// `Resources::model_sessions`); a request without it is refused by the
    /// field that names the model. Both are the client's words, non-empty,
    /// and stand where an ONNX file's digest would: in reports, an
    /// embedding's provenance and cache keys, so a changed model needs a new
    /// version.
    Client {
        /// The client's name for the model, non-empty.
        id: String,
        /// Its version, non-empty.
        version: String,
    },
}

/// Which ONNX file, and where and how it runs. Every field is the caller's.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct OnnxModel {
    /// Path to the ONNX model file.
    pub model_path: String,
    /// Path to the ONNX Runtime shared library (`libonnxruntime.dylib` /
    /// `.so` / `onnxruntime.dll`). Loaded once per process; a later request
    /// naming a different library is refused rather than silently served by
    /// the first.
    pub runtime_library: String,
    /// Where the model executes.
    pub provider: ExecutionProvider,
    /// How its ONNX Runtime session is built.
    pub session: SessionSpec,
}

/// The model that ran, as every report names it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ModelRan {
    /// An ONNX file run by ONNX Runtime.
    Onnx {
        /// The model file's name, without its directory.
        file: String,
        /// The provider it ran on.
        provider: ExecutionProvider,
        /// The ONNX Runtime release that ran it.
        runtime_version: String,
    },
    /// A client's, as its `ModelSession::client` states it.
    Client {
        /// The client's name for the model.
        id: String,
        /// Its version.
        version: String,
    },
}

impl std::fmt::Display for ModelRan {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelRan::Onnx {
                file,
                provider,
                runtime_version,
            } => write!(f, "{file} ({provider:?}, ONNX Runtime {runtime_version})"),
            ModelRan::Client { id, version } => write!(f, "client model `{id}` {version}"),
        }
    }
}

/// Which model exactly, whatever machine it is on: what an embedding records
/// of its encoder, and what a decoder names the encoder it pairs with by.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ModelIdentity {
    /// An ONNX file, by its SHA-256: 64 lowercase hex digits.
    File {
        /// The file's SHA-256, 64 lowercase hex digits.
        sha256: String,
    },
    /// A client's model, by the id and version it states.
    Client {
        /// The client's name for the model.
        id: String,
        /// Its version.
        version: String,
    },
}

impl ModelIdentity {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        match self {
            ModelIdentity::File { sha256 } if !is_sha256(sha256) => Err(PixlError::invalid(
                &format!("{field}.sha256"),
                format!("must be 64 lowercase hex digits (a SHA-256), got `{sha256}`"),
            )),
            ModelIdentity::File { .. } => Ok(()),
            ModelIdentity::Client { id, version } => validate_client(id, version, field),
        }
    }
}

impl std::fmt::Display for ModelIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ModelIdentity::File { sha256 } => write!(f, "{sha256}"),
            ModelIdentity::Client { id, version } => write!(f, "client model `{id}` {version}"),
        }
    }
}

fn is_sha256(s: &str) -> bool {
    s.len() == 64 && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// A client's model is named by an id and a version, both said.
fn validate_client(id: &str, version: &str, field: &str) -> Result<(), PixlError> {
    for (what, said) in [("id", id), ("version", version)] {
        if said.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.{what}"),
                "must be non-empty: a client's model is known by its id and version",
            ));
        }
    }
    Ok(())
}

/// An ONNX model in a build that cannot run one. `field` names it.
pub(crate) fn absent(field: &str) -> PixlError {
    PixlError::NotImplemented {
        feature: format!("{field}: an ONNX model (this build lacks the `enhance` feature)"),
    }
}

/// Hold `model` to the one ONNX Runtime a process loads: `first` is the
/// library the first ONNX model of a request named. A client's names none.
pub(crate) fn one_runtime<'a>(
    model: &'a ModelRef,
    first: &mut Option<&'a str>,
    field: &str,
) -> Result<(), PixlError> {
    let ModelRef::Onnx(m) = model else {
        return Ok(());
    };
    match *first {
        Some(r) if r != m.runtime_library => Err(PixlError::invalid(
            &format!("{field}.runtime_library"),
            format!("a process loads one ONNX Runtime; an earlier model names {r}"),
        )),
        Some(_) => Ok(()),
        None => {
            *first = Some(&m.runtime_library);
            Ok(())
        }
    }
}

/// How the ONNX Runtime session is built. ONNX Runtime has a default for
/// each of these; PIXL states them instead, so a request says what ran.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SessionSpec {
    /// Intra-op threads, `1..=1024`. The model's own arithmetic may depend on
    /// this count (ONNX Runtime splits reductions by it); PIXL's does not.
    pub threads: u32,
    /// How far ONNX Runtime rewrites the graph.
    pub optimisation: GraphOptimisation,
    /// Ask ONNX Runtime for deterministic kernels where it has a choice
    /// (`SetDeterministicCompute`). Whether a provider honours it is the
    /// provider's business; the CPU provider does.
    pub deterministic: bool,
    /// Whether ONNX Runtime's intra-op workers spin waiting for work after a
    /// run (`session.intra_op.allow_spinning`, Pass 114). `true` is ONNX
    /// Runtime's own default: lower latency between back-to-back runs, CPU
    /// burned while the host is idle. `false` lets an idle host sleep. Never
    /// changes a sample. PIXL builds no inter-op pool (it never asks for
    /// parallel execution), so there is no inter-op setting.
    pub intra_op_spinning: bool,
    /// Free input dimensions fixed by name before the session is built
    /// (ONNX Runtime's `AddFreeDimensionOverrideByName`); empty leaves every
    /// dimension as the graph has it. The caller derives the values, from
    /// its `ModelInput::Fixed` size for a tiled model (batch 1); the roster
    /// names each model's dimensions. CoreML takes a graph whole only when
    /// no input dimension is free (`static_shapes`, Pass 95c). Each name
    /// must be one of the graph's inputs' (refused by
    /// `session.dimensions[i].name` when the model loads), each value
    /// `1..=65536`.
    pub dimensions: Vec<DimensionOverride>,
    /// ONNX Runtime's CPU memory arena (`EnableCpuMemArena`, Pass 130),
    /// for every provider: a CoreML, CUDA or DirectML session keeps its
    /// CPU-side tensors there too. `true` is ONNX Runtime's own default: the
    /// arena keeps the largest working memory a run has needed until the
    /// session drops, so repeated runs allocate nothing. `false` allocates
    /// per run and frees at once. Measured on SAM 3's image encoder (Linux,
    /// 8 threads, ten embeddings): about 9 GB resident with the arena, 3.6
    /// GB without, at the same speed (660 against 671 s for fifty). Never
    /// changes a sample.
    pub cpu_arena: bool,
}

/// One input dimension fixed by its name in the graph.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DimensionOverride {
    /// The dimension's symbolic name in the ONNX graph (`dim_param`), e.g.
    /// `height`.
    pub name: String,
    /// The size the dimension takes, 1..=65536.
    pub value: u32,
}

/// ONNX Runtime's graph optimisation level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum GraphOptimisation {
    /// No rewrites: the graph as the file has it.
    Disable,
    /// Semantics-preserving rewrites: constant folding, redundant nodes.
    Basic,
    /// Plus complex node fusions.
    Extended,
    /// Everything, layout optimisations included (ONNX Runtime's default).
    All,
}

/// How one image tensor is laid out and scaled — a model's input or its
/// output.
///
/// A sample `v` in `0..=1` goes into the tensor as `(v − mean) / std` and
/// comes out of it as `t · std + mean`, per channel: a model trained on
/// `0..=1` is mean 0, std 1; on `0..=255`, mean 0, std 1/255; on `−1..=1`,
/// mean 0.5, std 0.5; ImageNet normalisation is its own numbers.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TensorSpec {
    /// The tensor's name in the graph. Checked when the model loads.
    pub name: String,
    /// Where the channel axis sits.
    pub layout: TensorLayout,
    /// Which of red and blue comes first.
    pub order: ChannelOrder,
    /// Checked against the type the model declares.
    pub element: TensorElement,
    /// Subtracted from each channel of a `0..=1` sample.
    pub mean: Rgb,
    /// Divides each channel after the mean is subtracted.
    pub std: Rgb,
}

/// Where the channel axis sits in a batch-of-one image tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TensorLayout {
    /// `[1, C, H, W]`: planar. What PyTorch exports.
    Nchw,
    /// `[1, H, W, C]`: interleaved. What TensorFlow exports.
    Nhwc,
}

/// The order of the three colour channels in the tensor.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ChannelOrder {
    /// Red, green, blue.
    Rgb,
    /// OpenCV-trained models.
    Bgr,
}

/// The tensor's element type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TensorElement {
    /// 32-bit float.
    F32,
    /// IEEE half precision: 11 significant bits, so a `0..=1` sample is
    /// carried to about 1/2048 — finer than 8-bit output, coarser than 16.
    F16,
}

/// The input sizes a model takes, and how an image is cut to fit them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ModelInput {
    /// Any height and width that are multiples of `multiple`. The image is
    /// cut into cores of `tile × tile` source pixels, each fed with
    /// `overlap` pixels of context on every side that has a neighbour and
    /// padded by edge replication up to `multiple`; neighbours cross-fade
    /// over the middle `overlap` pixels around their boundary, so a model
    /// whose reach is at most `overlap / 2` is exactly seamless (see
    /// [`tiling`]). `tile ≥ 32`, `2 · overlap < tile`, `1 ≤ multiple ≤
    /// tile`.
    Dynamic {
        /// The side of one core, in source pixels, at least 32.
        tile: u32,
        /// Context fed around each core, in source pixels; twice it is below
        /// `tile`.
        overlap: u32,
        /// The model's required multiple of height and width, `1..=tile`.
        multiple: u32,
    },
    /// Exactly `width × height`, as a fixed-shape export demands. Cores are
    /// `(width − 2·overlap) × (height − 2·overlap)`; every window — context
    /// included, and the whole image when it is smaller — is padded by edge
    /// replication to exactly the model's size and the output cropped back.
    /// `width, height ≥ 8`, `4 · overlap ≤ min(width, height)`.
    Fixed {
        /// The model's input width in pixels, at least 8.
        width: u32,
        /// The model's input height in pixels, at least 8.
        height: u32,
        /// Context inside each window's edge, in pixels; four times it is at
        /// most the shorter side.
        overlap: u32,
    },
}

/// The encoding pixels are in when a model sees them. A model never sees
/// linear light as it stands: `Srgb` is display-encoded, and `PixlRgb`
/// states the curve its linear samples go through.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ModelSpace {
    /// sRGB-encoded, what nearly every published image model was trained
    /// on. Colour outside sRGB (a Display P3 red) cannot be said in `0..=1`
    /// sRGB: it is clipped on the way in, and the report counts every clipped
    /// sample.
    Srgb,
    /// Linear PixlRGB (the working space's primaries, D65), `1.0` the
    /// source's white, each sample through `encoding` on the way in and
    /// back through it on the way out (Pass 137): what a model trained on
    /// scene-referred light reads. Values above white and below black are
    /// kept as far as the encoding's peak; past it they are clamped and
    /// counted in `input_clipped`. The tensors' range is `−1..=1`.
    ///
    /// A `Model` step of the enhance chain and the calls that show a frame
    /// to a grid (`segment`, `prompt_embedding`, `faces`) take it; an
    /// upscaler, an inpainter and a step that measures its noise
    /// (`ConditionValue::MeasuredNoise`) refuse it by field. The graph must
    /// state the same space in its metadata (`pixl.model_space`: the
    /// request's own JSON for this field), which PIXL's exporter writes; a
    /// graph that states none is refused by this field, because a model run
    /// through another curve still answers a picture.
    PixlRgb {
        /// The curve between linear samples and the tensor.
        encoding: ModelEncoding,
    },
}

/// The curve between linear samples and what a model reads (Pass 137). No
/// linear variant and no default: the curve is always stated.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ModelEncoding {
    /// A logarithm, odd about zero. With `n = ln(1 + gain · peak)`:
    /// - in: `y = sign(x) · ln(1 + gain · min(|x|, peak)) / n`, in `−1..=1`;
    /// - out: `x = sign(y) · (exp(min(|y|, 1) · n) − 1) / gain`, in
    ///   `−peak..=peak`.
    ///
    /// `gain` sets where the curve bends (its slope at black is `gain / n`)
    /// and `peak` is the largest linear value it carries, in units of
    /// white: at `gain` 64, `peak` 64, white reads 0.50 and 18% grey 0.30.
    /// Both finite, `gain > 0`, `peak ≥ 1` (refused by `….encoding.gain`
    /// and `….encoding.peak`). Evaluated in `f64` and rounded once to
    /// `f32`; a file of test vectors holds it and the trainer to
    /// the same numbers.
    Log {
        /// Where the curve bends; finite and above 0.
        gain: f32,
        /// The largest linear value carried, in units of white; finite, at
        /// least 1.
        peak: f32,
    },
}

/// A [`ModelEncoding`]'s constants, worked out once for a buffer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Curve {
    gain: f64,
    peak: f32,
    /// `ln(1 + gain · peak)`.
    n: f64,
}

impl ModelEncoding {
    /// `field` is the encoding's own (`….model_space.encoding`).
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        let ModelEncoding::Log { gain, peak } = *self;
        if !(gain.is_finite() && gain > 0.0) {
            return Err(PixlError::invalid(
                &format!("{field}.gain"),
                format!("must be finite and above 0, got {gain}"),
            ));
        }
        if !(peak.is_finite() && peak >= 1.0) {
            return Err(PixlError::invalid(
                &format!("{field}.peak"),
                format!(
                    "must be finite and at least 1 (the largest linear value the curve carries, in units of white), got {peak}"
                ),
            ));
        }
        Ok(())
    }

    pub(crate) fn curve(self) -> Curve {
        let ModelEncoding::Log { gain, peak } = self;
        Curve {
            gain: f64::from(gain),
            peak,
            n: (f64::from(gain) * f64::from(peak)).ln_1p(),
        }
    }

    /// The encoding as a graph's metadata states it: the request's own JSON
    /// for it.
    pub(crate) fn json(self) -> String {
        let ModelEncoding::Log { gain, peak } = self;
        format!("{{\"Log\":{{\"gain\":{gain:?},\"peak\":{peak:?}}}}}")
    }

    /// [`json`](Self::json), read back; `None` for anything else.
    pub(crate) fn from_json(v: &serde_json::Value) -> Option<ModelEncoding> {
        let map = v.as_object().filter(|m| m.len() == 1)?;
        let log = map.get("Log")?.as_object().filter(|m| m.len() == 2)?;
        Some(ModelEncoding::Log {
            gain: log.get("gain")?.as_f64()? as f32,
            peak: log.get("peak")?.as_f64()? as f32,
        })
    }

    /// The encoding in words, for a report.
    pub(crate) fn describe(self) -> String {
        let ModelEncoding::Log { gain, peak } = self;
        format!("a log curve (gain {gain}, peak {peak})")
    }
}

impl Curve {
    /// The largest linear value the curve carries.
    pub(crate) fn peak(&self) -> f32 {
        self.peak
    }

    /// Linear → the model's `−1..=1`. A value past the peak is the peak's;
    /// a NaN stays one.
    #[inline]
    pub(crate) fn encode(&self, x: f32) -> f32 {
        if x.is_nan() {
            return x;
        }
        let y = (self.gain * f64::from(x.abs().min(self.peak))).ln_1p() / self.n;
        (y as f32).copysign(x)
    }

    /// The model's `−1..=1` → linear, in `−peak..=peak`. A value past ±1
    /// is ±1's; a NaN stays one.
    #[inline]
    pub(crate) fn decode(&self, y: f32) -> f32 {
        if y.is_nan() {
            return y;
        }
        let x = (f64::from(y.abs().min(1.0)) * self.n).exp_m1() / self.gain;
        // The peak exactly at ±1, whatever the last rounding did.
        (x as f32).min(self.peak).copysign(y)
    }

    /// The curve's slope at `x`, `d encode / d x`: what a small change in a
    /// linear sample (its noise, say) becomes after the curve,
    /// `gain / ((1 + gain·|x|) · n)`. Even and never negative; 0 at the
    /// peak and past it, where the curve is flat; a NaN stays one.
    #[inline]
    pub(crate) fn slope(&self, x: f32) -> f32 {
        if x.is_nan() {
            return x;
        }
        let a = x.abs();
        if a >= self.peak {
            return 0.0;
        }
        (self.gain / ((1.0 + self.gain * f64::from(a)) * self.n)) as f32
    }

    /// Encode `buf` in place and count the samples that lay past the peak
    /// by more than [`CLIP_TOLERANCE`] (a NaN counts and becomes 0). An
    /// integer sum per run.
    pub(crate) fn encode_counted(&self, buf: &mut [f32], threads: usize) -> u64 {
        crate::par::map_runs(buf, 1, threads, |_, run| {
            let mut moved = 0u64;
            for v in run.iter_mut() {
                moved += u64::from(v.is_nan() || v.abs() - self.peak > CLIP_TOLERANCE);
                *v = if v.is_nan() { 0.0 } else { self.encode(*v) };
            }
            moved
        })
        .into_iter()
        .sum()
    }

    /// Decode `buf` in place.
    pub(crate) fn decode_all(&self, buf: &mut [f32], threads: usize) {
        crate::par::for_each_run(buf, 1, threads, |_, run| {
            for v in run.iter_mut() {
                *v = self.decode(*v);
            }
        });
    }
}

impl ModelSpace {
    /// The space's own numbers; `field` is the `model_space` field.
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        match self {
            ModelSpace::Srgb => Ok(()),
            ModelSpace::PixlRgb { encoding } => encoding.validate(&format!("{field}.encoding")),
        }
    }

    /// The curve of a `PixlRgb` space.
    pub(crate) fn curve(&self) -> Option<Curve> {
        match self {
            ModelSpace::PixlRgb { encoding } => Some(encoding.curve()),
            ModelSpace::Srgb => None,
        }
    }

    /// The range a model's samples are in, before a tensor's mean and std.
    pub(crate) fn range(&self) -> (f32, f32) {
        match self {
            ModelSpace::Srgb => (0.0, 1.0),
            ModelSpace::PixlRgb { .. } => (-1.0, 1.0),
        }
    }

    /// Refuse `PixlRgb` where a model kind does not take it (an upscaler,
    /// an inpainter), by `field` (the `model_space` field).
    pub(crate) fn encoded_only(&self, field: &str, what: &str) -> Result<(), PixlError> {
        match self {
            ModelSpace::Srgb => Ok(()),
            ModelSpace::PixlRgb { .. } => Err(PixlError::invalid(
                field,
                format!(
                    "{what} does not take ModelSpace::PixlRgb (a Model step of the enhance chain, segment, prompt_embedding and faces do) — state ModelSpace::Srgb"
                ),
            )),
        }
    }

    /// The space as a graph's metadata states it (`pixl.model_space`): the
    /// request's own JSON for the field.
    pub(crate) fn json(&self) -> String {
        match self {
            ModelSpace::Srgb => "\"Srgb\"".to_string(),
            ModelSpace::PixlRgb { encoding } => {
                format!("{{\"PixlRgb\":{{\"encoding\":{}}}}}", encoding.json())
            }
        }
    }

    /// [`json`](Self::json), read back; `None` for anything else.
    pub(crate) fn from_json(text: &str) -> Option<ModelSpace> {
        match serde_json::from_str::<serde_json::Value>(text).ok()? {
            serde_json::Value::String(s) if s == "Srgb" => Some(ModelSpace::Srgb),
            serde_json::Value::Object(map) if map.len() == 1 => {
                let inner = map.get("PixlRgb")?.as_object().filter(|m| m.len() == 1)?;
                Some(ModelSpace::PixlRgb {
                    encoding: ModelEncoding::from_json(inner.get("encoding")?)?,
                })
            }
            _ => None,
        }
    }

    /// The space in words, for a report.
    pub(crate) fn describe(&self) -> String {
        match self {
            ModelSpace::Srgb => "sRGB, 0–1".to_string(),
            ModelSpace::PixlRgb { encoding } => {
                format!("linear PixlRGB through {}, −1–1", encoding.describe())
            }
        }
    }
}

/// A restoring model — ×1: denoise, deblur, compression-artifact removal —
/// as a step of `ConvertRequest::enhance`. Every field is the caller's.
///
/// The model takes one image tensor (plus any `conditioning`) and returns
/// one of the same size. Its answer is blended with what it was shown:
/// `x + strength · (model(x) − x)`, in the model's space. Under
/// [`ModelSpace::PixlRgb`] the tensors hold `−1..=1` in place of `0..=1`,
/// and a `MeasuredNoise` conditioning is refused.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct EnhancerRef {
    /// The model file and how its session is made.
    pub model: ModelRef,
    /// The encoding pixels are in when the model sees them.
    pub model_space: ModelSpace,
    /// How the image tensor is laid out and scaled.
    pub input: TensorSpec,
    /// How the output tensor is laid out and scaled.
    pub output: TensorSpec,
    /// The sizes the model takes and how the frame is cut to fit them.
    pub tiling: ModelInput,
    /// How much of the model's answer to keep, `0 < strength ≤ 1`. 1 is the
    /// model's answer alone.
    pub strength: f32,
    /// What else the model is told, beside the image: a noise level, a
    /// quality. Empty when the image is the only input.
    pub conditioning: Vec<Conditioning>,
}

/// One extra input a model takes beside the image.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Conditioning {
    /// A constant plane appended to the image tensor's channels, after the
    /// three colour channels and in the order stated (DRUNet's noise-level
    /// map: RGB then σ). The value goes into the tensor as it is — the
    /// image's mean and std do not apply to it.
    Channel {
        /// What the plane is filled with.
        value: ConditionValue,
    },
    /// A separate input tensor named `name`, every element `value`, of the
    /// shape and element type the model declares (a dynamic dimension is 1):
    /// FFDNet's σ, FBCNN's quality.
    Tensor {
        /// The input tensor's name in the graph.
        name: String,
        /// What every element is set to.
        value: ConditionValue,
    },
}

/// What a conditioning input is set to.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ConditionValue {
    /// Exactly this number, in the model's own units (DRUNet: σ / 255 for a
    /// σ in 8-bit code values; FBCNN: 1 − quality / 100).
    Stated {
        /// The number fed; finite.
        value: f32,
    },
    /// `gain × σ̂`, where σ̂ is the noise standard deviation the kernel
    /// denoiser's estimator (`denoise::noise_sigma`) measures on the BT.709
    /// luma of the whole frame as the model is shown it, in `0..=1` units —
    /// once, before tiling, so every tile is told the same. `gain` converts
    /// to the model's units and corrects for the estimator reading luma: for
    /// a model that wants the per-channel σ of independent noise, luma σ is
    /// 0.75 of it, so a gain near 1.33.
    MeasuredNoise {
        /// Multiplies the measured noise; finite.
        gain: f32,
    },
}

impl EnhancerRef {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        self.model.validate(&format!("{field}.model"))?;
        self.model_space.validate(&format!("{field}.model_space"))?;
        self.input.validate(&format!("{field}.input"))?;
        self.output.validate(&format!("{field}.output"))?;
        self.tiling.validate(&format!("{field}.tiling"))?;
        if !(self.strength.is_finite() && self.strength > 0.0 && self.strength <= 1.0) {
            return Err(PixlError::invalid(
                &format!("{field}.strength"),
                format!(
                    "must be above 0 and at most 1 (a step at 0 does nothing — remove it), got {}",
                    self.strength
                ),
            ));
        }
        let mut tensor_names: Vec<(usize, &str)> = Vec::new();
        for (i, c) in self.conditioning.iter().enumerate() {
            let at = format!("{field}.conditioning[{i}]");
            let value = match c {
                Conditioning::Channel { value } => value,
                Conditioning::Tensor { name, value } => {
                    if name.is_empty() || *name == self.input.name {
                        return Err(PixlError::invalid(
                            &format!("{at}.name"),
                            "must name a model input other than the image",
                        ));
                    }
                    if let Some((j, _)) = tensor_names.iter().find(|(_, n)| n == name) {
                        return Err(PixlError::invalid(
                            &format!("{at}.name"),
                            format!("`{name}` is already named at conditioning[{j}]"),
                        ));
                    }
                    tensor_names.push((i, name));
                    value
                }
            };
            match *value {
                ConditionValue::Stated { value } if !value.is_finite() => {
                    return Err(PixlError::invalid(
                        &format!("{at}.value"),
                        format!("must be finite, got {value}"),
                    ));
                }
                ConditionValue::MeasuredNoise { gain } if !(gain.is_finite() && gain > 0.0) => {
                    return Err(PixlError::invalid(
                        &format!("{at}.value.gain"),
                        format!("must be finite and above 0, got {gain}"),
                    ));
                }
                // The estimator reads display-encoded luma in `0..=1`; its
                // σ̂ of a log-encoded linear frame is no model's unit.
                ConditionValue::MeasuredNoise { .. }
                    if matches!(self.model_space, ModelSpace::PixlRgb { .. }) =>
                {
                    return Err(PixlError::invalid(
                        &format!("{at}.value"),
                        "ConditionValue::MeasuredNoise measures display-encoded luma in 0..=1, which a ModelSpace::PixlRgb step is not shown — state the value (ConditionValue::Stated)",
                    ));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

impl ModelRef {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        match self {
            ModelRef::Onnx(m) => m.validate(field),
            ModelRef::Client { id, version } => validate_client(id, version, field),
        }
    }

    /// The model in a few words, for a refusal: its path, or its id and
    /// version.
    pub(crate) fn label(&self) -> String {
        match self {
            ModelRef::Onnx(m) => m.model_path.clone(),
            ModelRef::Client { id, version } => format!("client model `{id}` {version}"),
        }
    }

    /// The model's short name, for a report's line: its file's, or its id.
    pub(crate) fn name(&self) -> String {
        match self {
            ModelRef::Onnx(m) => m.file_name(),
            ModelRef::Client { id, .. } => id.clone(),
        }
    }
}

impl OnnxModel {
    /// The model file's name, without its directory.
    pub(crate) fn file_name(&self) -> String {
        std::path::Path::new(&self.model_path)
            .file_name()
            .map_or_else(
                || self.model_path.clone(),
                |n| n.to_string_lossy().into_owned(),
            )
    }

    fn validate(&self, field: &str) -> Result<(), PixlError> {
        if self.model_path.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.model_path"),
                "must name a model file",
            ));
        }
        if self.runtime_library.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.runtime_library"),
                "must name the ONNX Runtime shared library",
            ));
        }
        if !(1..=1024).contains(&self.session.threads) {
            return Err(PixlError::invalid(
                &format!("{field}.session.threads"),
                format!("must be 1–1024, got {}", self.session.threads),
            ));
        }
        for (i, d) in self.session.dimensions.iter().enumerate() {
            let at = format!("{field}.session.dimensions[{i}]");
            if d.name.is_empty() {
                return Err(PixlError::invalid(
                    &format!("{at}.name"),
                    "must name a dimension of the graph's inputs",
                ));
            }
            if self.session.dimensions[..i]
                .iter()
                .any(|e| e.name == d.name)
            {
                return Err(PixlError::invalid(
                    &format!("{at}.name"),
                    format!("`{}` is fixed twice", d.name),
                ));
            }
            if !(1..=65536).contains(&d.value) {
                return Err(PixlError::invalid(
                    &format!("{at}.value"),
                    format!("must be 1–65536, got {}", d.value),
                ));
            }
        }
        if let ExecutionProvider::CoreMl {
            cache: Some(cache), ..
        } = &self.provider
        {
            cache.validate(&format!("{field}.provider.CoreMl.cache"))?;
        }
        Ok(())
    }
}

/// The name of the subdirectory a CoreML load compiles into (OBS-4):
/// `<sha256>-<16 hex digits>`, the second part the first 8 bytes of the
/// SHA-256 of a line naming everything else that changes what CoreML
/// compiles — the ONNX Runtime version, the CoreML options, the graph
/// optimisation and the fixed dimensions, in their stated order. `None` for
/// a provider other than CoreML or a CoreML provider without a cache.
#[cfg(any(feature = "enhance", test))]
pub(crate) fn coreml_cache_key(model: &OnnxModel, runtime_version: &str) -> Option<String> {
    use sha2::Digest;
    let ExecutionProvider::CoreMl {
        units,
        format,
        static_shapes,
        low_precision_gpu,
        cache: Some(cache),
    } = &model.provider
    else {
        return None;
    };
    let dims: Vec<String> = model
        .session
        .dimensions
        .iter()
        .map(|d| format!("{:?}={}", d.name, d.value))
        .collect();
    let line = format!(
        "pixl-coreml-cache-v1;ort={runtime_version};units={units:?};format={format:?};static={static_shapes};low_precision_gpu={low_precision_gpu};optimisation={:?};dimensions=[{}]",
        model.session.optimisation,
        dims.join(",")
    );
    let digest = sha2::Sha256::digest(line.as_bytes());
    let short: String = digest[..8].iter().map(|b| format!("{b:02x}")).collect();
    Some(format!("{}-{short}", cache.sha256))
}

impl crate::request::CoreMlCache {
    /// The fields alone, before anything is read: an absolute directory and
    /// a SHA-256 written as 64 lowercase hex digits. Whether the directory
    /// exists and the digest is the file's is checked when the model loads.
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        if self.dir.is_empty() || !std::path::Path::new(&self.dir).is_absolute() {
            return Err(PixlError::invalid(
                &format!("{field}.dir"),
                format!(
                    "must be an absolute path to a directory the host owns, got `{}`",
                    self.dir
                ),
            ));
        }
        if !is_sha256(&self.sha256) {
            return Err(PixlError::invalid(
                &format!("{field}.sha256"),
                format!(
                    "must be the model file's SHA-256 as 64 lowercase hex digits (the roster's `sha256`), got `{}`",
                    self.sha256
                ),
            ));
        }
        Ok(())
    }
}

impl TensorSpec {
    /// The shape most published image models use — PyTorch's `[1, 3, h, w]`,
    /// RGB, `f32`, `0..=1` — under the tensor name `name`. A named
    /// convention, not a default: every field is still stated.
    pub fn nchw_rgb_unit(name: &str) -> TensorSpec {
        TensorSpec {
            name: name.to_string(),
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
        }
    }

    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        if self.name.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.name"),
                "must name the tensor in the graph",
            ));
        }
        for (c, m, s) in [
            ("r", self.mean.r, self.std.r),
            ("g", self.mean.g, self.std.g),
            ("b", self.mean.b, self.std.b),
        ] {
            if !m.is_finite() {
                return Err(PixlError::invalid(
                    &format!("{field}.mean.{c}"),
                    format!("must be finite, got {m}"),
                ));
            }
            if !(s.is_finite() && s != 0.0) {
                return Err(PixlError::invalid(
                    &format!("{field}.std.{c}"),
                    format!("must be finite and non-zero, got {s}"),
                ));
            }
        }
        Ok(())
    }
}

impl ModelInput {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        match *self {
            ModelInput::Dynamic {
                tile,
                overlap,
                multiple,
            } => {
                if tile < 32 {
                    return Err(PixlError::invalid(
                        &format!("{field}.tile"),
                        format!("must be at least 32 pixels, got {tile}"),
                    ));
                }
                // In u64: a host-supplied overlap of 2^31 wraps *2 to 0 in
                // release and passes, then underflows the tiling layout.
                if u64::from(overlap) * 2 >= u64::from(tile) {
                    return Err(PixlError::invalid(
                        &format!("{field}.overlap"),
                        format!("must be less than half the tile ({tile}), got {overlap}"),
                    ));
                }
                if multiple == 0 || multiple > tile {
                    return Err(PixlError::invalid(
                        &format!("{field}.multiple"),
                        format!("must be between 1 and the tile size ({tile}), got {multiple}"),
                    ));
                }
            }
            ModelInput::Fixed {
                width,
                height,
                overlap,
            } => {
                if width < 8 || height < 8 {
                    return Err(PixlError::invalid(
                        &format!("{field}.width"),
                        format!("a fixed input must be at least 8×8, got {width}×{height}"),
                    ));
                }
                if u64::from(overlap) * 4 > u64::from(width.min(height)) {
                    return Err(PixlError::invalid(
                        &format!("{field}.overlap"),
                        format!(
                            "must be at most a quarter of the smaller side ({}), got {overlap}",
                            width.min(height)
                        ),
                    ));
                }
            }
        }
        Ok(())
    }
}

/// How far a sample may sit outside `0..=1` and still not count as clipped:
/// half a 16-bit step. A smaller excursion is float noise from the colour
/// engine or the model at pure black and white, and changes no output
/// sample at any depth; it is clamped all the same.
/// A fully saturated colour, on the edge of the model's space, can land up to
/// six of those steps outside after its move there (measured), and counts.
pub(crate) const CLIP_TOLERANCE: f32 = 0.5 / 65535.0;

/// `0..=1` samples → tensor values: `(v − mean) / std`, in the layout and
/// channel order the spec states, for a `w × h` tile of interleaved RGB,
/// followed by one constant channel per `extra` value (a conditioning plane,
/// as it is, after the colour channels whatever their order).
pub(crate) fn pack(rgb: &[f32], w: usize, h: usize, spec: &TensorSpec, extra: &[f32]) -> Vec<f32> {
    let n = w * h;
    let ch = 3 + extra.len();
    let mean = [spec.mean.r, spec.mean.g, spec.mean.b];
    let std = [spec.std.r, spec.std.g, spec.std.b];
    let slot = |c: usize| match spec.order {
        ChannelOrder::Rgb => c,
        ChannelOrder::Bgr => 2 - c,
    };
    let mut out = vec![0f32; n * ch];
    for (i, px) in rgb.as_chunks::<3>().0.iter().enumerate().take(n) {
        for c in 0..3 {
            let v = (px[c] - mean[c]) / std[c];
            match spec.layout {
                TensorLayout::Nchw => out[slot(c) * n + i] = v,
                TensorLayout::Nhwc => out[i * ch + slot(c)] = v,
            }
        }
        for (e, &v) in extra.iter().enumerate() {
            match spec.layout {
                TensorLayout::Nchw => out[(3 + e) * n + i] = v,
                TensorLayout::Nhwc => out[i * ch + 3 + e] = v,
            }
        }
    }
    out
}

/// Tensor values → samples: `t · std + mean` back in RGB order, interleaved,
/// each clamped to `range` (the model space's: `0..=1`, or `−1..=1` under
/// [`ModelSpace::PixlRgb`]) — models overshoot, and the graphs PIXL has been
/// handed clamp nothing themselves. Returns the samples and how many were
/// clamped by more than [`CLIP_TOLERANCE`] (NaN counts, and becomes 0).
pub(crate) fn unpack(
    data: &[f32],
    w: usize,
    h: usize,
    spec: &TensorSpec,
    (lo, hi): (f32, f32),
) -> (Vec<f32>, u64) {
    let n = w * h;
    let mean = [spec.mean.r, spec.mean.g, spec.mean.b];
    let std = [spec.std.r, spec.std.g, spec.std.b];
    let slot = |c: usize| match spec.order {
        ChannelOrder::Rgb => c,
        ChannelOrder::Bgr => 2 - c,
    };
    let mut out = vec![0f32; n * 3];
    let mut clamped = 0u64;
    for i in 0..n {
        for c in 0..3 {
            let t = match spec.layout {
                TensorLayout::Nchw => data[slot(c) * n + i],
                TensorLayout::Nhwc => data[i * 3 + slot(c)],
            };
            let v = t * std[c] + mean[c];
            let kept = if v.is_nan() { 0.0 } else { v.clamp(lo, hi) };
            clamped += u64::from(v.is_nan() || (kept - v).abs() > CLIP_TOLERANCE);
            out[i * 3 + c] = kept;
        }
    }
    (out, clamped)
}

#[cfg(test)]
mod tests {
    use super::*;

    const SHA: &str = "35ec1ecd9ee7f85073c99c00020b7f6751b69506eeacf683bc8665f6117f85b0";

    fn cached(
        provider: impl Fn(Option<crate::request::CoreMlCache>) -> ExecutionProvider,
    ) -> OnnxModel {
        OnnxModel {
            model_path: "/models/m.onnx".into(),
            runtime_library: "/rt/libonnxruntime.dylib".into(),
            provider: provider(Some(crate::request::CoreMlCache {
                dir: absolute(),
                sha256: SHA.into(),
            })),
            session: SessionSpec {
                threads: 4,
                optimisation: GraphOptimisation::All,
                deterministic: true,
                intra_op_spinning: false,
                cpu_arena: true,
                dimensions: Vec::new(),
            },
        }
    }

    /// An absolute directory on this platform.
    fn absolute() -> String {
        std::env::temp_dir().to_string_lossy().into_owned()
    }

    fn coreml(cache: Option<crate::request::CoreMlCache>) -> ExecutionProvider {
        ExecutionProvider::CoreMl {
            units: crate::request::CoreMlUnits::CpuAndGpu,
            format: crate::request::CoreMlFormat::MlProgram,
            static_shapes: true,
            low_precision_gpu: false,
            cache,
        }
    }

    /// OBS-4: the key is the file's digest, then a digest of everything else
    /// that changes the compile; the same configuration always gives the
    /// same key, and any change in it another.
    #[test]
    fn the_coreml_cache_key_names_the_file_and_the_compile() {
        let base = cached(coreml);
        let key = coreml_cache_key(&base, "1.23.0").unwrap();
        assert_eq!(key.len(), 64 + 1 + 16, "{key}");
        assert!(key.starts_with(&format!("{SHA}-")));
        assert_eq!(coreml_cache_key(&base.clone(), "1.23.0").unwrap(), key);
        // Neither the path, the library nor the threads change the compile.
        let mut same = base.clone();
        same.model_path = "/elsewhere/m.onnx".into();
        same.runtime_library = "/other/libonnxruntime.dylib".into();
        same.session.threads = 8;
        same.session.cpu_arena = false;
        assert_eq!(coreml_cache_key(&same, "1.23.0").unwrap(), key);

        let mut changed: Vec<(String, String)> = Vec::new();
        let mut differ = |what: &str, m: OnnxModel, version: &str| {
            changed.push((what.to_string(), coreml_cache_key(&m, version).unwrap()));
        };
        differ("runtime", base.clone(), "1.24.0");
        let with = |units, format, static_shapes, low_precision_gpu| OnnxModel {
            provider: ExecutionProvider::CoreMl {
                units,
                format,
                static_shapes,
                low_precision_gpu,
                cache: Some(crate::request::CoreMlCache {
                    dir: absolute(),
                    sha256: SHA.into(),
                }),
            },
            ..base.clone()
        };
        use crate::request::{CoreMlFormat as F, CoreMlUnits as U};
        differ("units", with(U::All, F::MlProgram, true, false), "1.23.0");
        differ(
            "format",
            with(U::CpuAndGpu, F::NeuralNetwork, true, false),
            "1.23.0",
        );
        differ(
            "static",
            with(U::CpuAndGpu, F::MlProgram, false, false),
            "1.23.0",
        );
        differ(
            "low precision",
            with(U::CpuAndGpu, F::MlProgram, true, true),
            "1.23.0",
        );
        let mut m = base.clone();
        m.session.optimisation = GraphOptimisation::Basic;
        differ("optimisation", m, "1.23.0");
        let mut m = base.clone();
        m.session.dimensions = vec![DimensionOverride {
            name: "height".into(),
            value: 512,
        }];
        differ("dimensions", m, "1.23.0");
        // A digest for another file: the same compile, another key.
        let mut m = base.clone();
        if let ExecutionProvider::CoreMl { cache: Some(c), .. } = &mut m.provider {
            c.sha256 = "0".repeat(64);
        }
        differ("file", m, "1.23.0");
        for (i, (what, k)) in changed.iter().enumerate() {
            assert_ne!(*k, key, "{what} must change the key");
            for (other, k2) in &changed[..i] {
                assert_ne!(k, k2, "{what} and {other} gave one key");
            }
        }

        // No cache, or another provider: no key.
        assert_eq!(coreml_cache_key(&cached(|_| coreml(None)), "1.23.0"), None);
        assert_eq!(
            coreml_cache_key(&cached(|_| ExecutionProvider::Cpu), "1.23.0"),
            None
        );
    }

    #[test]
    fn a_coreml_cache_is_refused_by_its_fields() {
        let refused = |dir: &str, sha256: &str| {
            let mut m = cached(coreml);
            if let ExecutionProvider::CoreMl { cache: Some(c), .. } = &mut m.provider {
                c.dir = dir.into();
                c.sha256 = sha256.into();
            }
            match m.validate("model") {
                Err(PixlError::InvalidRequest { field, .. }) => field,
                other => panic!("{other:?}"),
            }
        };
        assert!(cached(coreml).validate("model").is_ok());
        assert_eq!(refused("", SHA), "model.provider.CoreMl.cache.dir");
        assert_eq!(refused("cache", SHA), "model.provider.CoreMl.cache.dir");
        assert_eq!(
            refused(&absolute(), &SHA[1..]),
            "model.provider.CoreMl.cache.sha256"
        );
        assert_eq!(
            refused(&absolute(), &SHA.to_uppercase()),
            "model.provider.CoreMl.cache.sha256"
        );
    }

    fn spec(layout: TensorLayout, order: ChannelOrder, mean: f32, std: f32) -> TensorSpec {
        TensorSpec {
            name: "x".into(),
            layout,
            order,
            element: TensorElement::F32,
            mean: Rgb {
                r: mean,
                g: mean,
                b: mean,
            },
            std: Rgb {
                r: std,
                g: std,
                b: std,
            },
        }
    }

    #[test]
    fn packing_places_every_channel_where_the_spec_says() {
        // One 2×1 image: (0.1, 0.2, 0.3), (0.4, 0.5, 0.6).
        let rgb = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let nchw_rgb = pack(
            &rgb,
            2,
            1,
            &spec(TensorLayout::Nchw, ChannelOrder::Rgb, 0.0, 1.0),
            &[],
        );
        assert_eq!(nchw_rgb, [0.1, 0.4, 0.2, 0.5, 0.3, 0.6]);
        let nhwc_bgr = pack(
            &rgb,
            2,
            1,
            &spec(TensorLayout::Nhwc, ChannelOrder::Bgr, 0.0, 1.0),
            &[],
        );
        assert_eq!(nhwc_bgr, [0.3, 0.2, 0.1, 0.6, 0.5, 0.4]);
        let byte = pack(
            &rgb,
            2,
            1,
            &spec(TensorLayout::Nhwc, ChannelOrder::Rgb, 0.0, 1.0 / 255.0),
            &[],
        );
        assert!((byte[0] - 25.5).abs() < 1e-4);
        let signed = pack(
            &rgb,
            2,
            1,
            &spec(TensorLayout::Nchw, ChannelOrder::Rgb, 0.5, 0.5),
            &[],
        );
        assert!((signed[0] + 0.8).abs() < 1e-6);
    }

    #[test]
    fn conditioning_planes_follow_the_colour_channels_untouched() {
        let rgb = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let s = spec(TensorLayout::Nchw, ChannelOrder::Bgr, 0.5, 0.5);
        let t = pack(&rgb, 2, 1, &s, &[0.04]);
        assert_eq!(t.len(), 8);
        assert_eq!(&t[6..], [0.04, 0.04], "no mean/std on a conditioning plane");
        let s = spec(TensorLayout::Nhwc, ChannelOrder::Rgb, 0.0, 1.0);
        let t = pack(&rgb, 2, 1, &s, &[0.04, 7.0]);
        assert_eq!(t, [0.1, 0.2, 0.3, 0.04, 7.0, 0.4, 0.5, 0.6, 0.04, 7.0]);
    }

    #[test]
    fn unpacking_inverts_packing_and_counts_what_it_clamps() {
        let rgb: Vec<f32> = (0..12).map(|i| i as f32 / 11.0).collect();
        for layout in [TensorLayout::Nchw, TensorLayout::Nhwc] {
            for order in [ChannelOrder::Rgb, ChannelOrder::Bgr] {
                for (mean, std) in [(0.0, 1.0), (0.0, 1.0 / 255.0), (0.5, 0.5), (0.45, 0.22)] {
                    let s = spec(layout, order, mean, std);
                    let (back, clamped) = unpack(&pack(&rgb, 4, 1, &s, &[]), 4, 1, &s, (0.0, 1.0));
                    assert_eq!(clamped, 0);
                    for (a, b) in rgb.iter().zip(&back) {
                        assert!((a - b).abs() < 1e-5, "{layout:?} {order:?} {mean} {std}");
                    }
                }
            }
        }
        let s = spec(TensorLayout::Nchw, ChannelOrder::Rgb, 0.0, 1.0);
        let (out, clamped) = unpack(&[-0.2, 0.5, 1.3], 1, 1, &s, (0.0, 1.0));
        assert_eq!((out, clamped), (vec![0.0, 0.5, 1.0], 2));
        // A PixlRgb model's range keeps what lies below zero.
        let (out, clamped) = unpack(&[-0.2, -1.5, f32::NAN], 1, 1, &s, (-1.0, 1.0));
        assert_eq!((out, clamped), (vec![-0.2, -1.0, 0.0], 2));
    }

    /// The log curve's test vectors, which the trainer's suite reads
    /// too: each value the exact one
    /// rounded once to `f32`.
    fn vectors() -> serde_json::Value {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/vectors/log_curve.json");
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("missing {}: {e}", path.display()));
        serde_json::from_str(&text).unwrap()
    }

    fn from_bits(point: &serde_json::Value, key: &str) -> f32 {
        f32::from_bits(u32::from_str_radix(point[key].as_str().unwrap(), 16).unwrap())
    }

    /// The same sign and at most one `f32` step apart: the curve runs
    /// through libm's `ln_1p` and `exp_m1` in `f64` and rounds once, which
    /// lands on the exact value's `f32` wherever a platform's libm is within
    /// its usual half step.
    fn within_a_step(got: f32, want: f32) -> bool {
        got.to_bits().abs_diff(want.to_bits()) <= 1
    }

    #[test]
    fn the_log_curve_is_the_committed_vectors() {
        let file = vectors();
        let curves = file["curves"].as_array().unwrap();
        assert!(curves.len() >= 4);
        let mut points = 0;
        for c in curves {
            let (gain, peak) = (
                c["gain"].as_f64().unwrap() as f32,
                c["peak"].as_f64().unwrap() as f32,
            );
            let encoding = ModelEncoding::Log { gain, peak };
            // What a graph states is the request's own JSON, both ways.
            let space = ModelSpace::PixlRgb { encoding };
            let stated = c["model_space"].as_str().unwrap();
            assert_eq!(space.json(), stated);
            assert_eq!(ModelSpace::from_json(stated), Some(space));
            let mosaic = crate::raw::demosaic_model::MosaicEncoding::Curve { encoding };
            let stated = c["mosaic_encoding"].as_str().unwrap();
            assert_eq!(mosaic.json(), stated);
            assert_eq!(
                crate::raw::demosaic_model::MosaicEncoding::from_json(stated),
                Some(mosaic)
            );
            let curve = encoding.curve();
            for p in c["encode"].as_array().unwrap() {
                let (x, want) = (from_bits(p, "x_bits"), from_bits(p, "y_bits"));
                let got = curve.encode(x);
                assert!(
                    within_a_step(got, want),
                    "gain {gain}, peak {peak}: encode({x}) is {got}, the vector {want}"
                );
                points += 1;
            }
            for p in c["decode"].as_array().unwrap() {
                let (y, want) = (from_bits(p, "y_bits"), from_bits(p, "x_bits"));
                let got = curve.decode(y);
                assert!(
                    within_a_step(got, want),
                    "gain {gain}, peak {peak}: decode({y}) is {got}, the vector {want}"
                );
                points += 1;
            }
            // The slope a noise map is scaled by (Pass 138): even, and 0
            // from the peak on.
            for p in c["slope"].as_array().unwrap() {
                let (x, want) = (from_bits(p, "x_bits"), from_bits(p, "s_bits"));
                let got = curve.slope(x);
                assert!(
                    within_a_step(got, want),
                    "gain {gain}, peak {peak}: slope({x}) is {got}, the vector {want}"
                );
                assert_eq!(got.to_bits(), curve.slope(-x).to_bits());
                assert_eq!(got == 0.0, x.abs() >= peak, "slope({x}) = {got}");
                points += 1;
            }
        }
        assert!(points >= 400, "{points} points");
    }

    #[test]
    fn the_log_curve_undoes_itself_and_is_odd() {
        for (gain, peak) in [(64.0f32, 64.0f32), (16.0, 8.0), (1.0, 1.0), (1000.0, 16.0)] {
            let curve = ModelEncoding::Log { gain, peak }.curve();
            assert_eq!(curve.peak(), peak);
            let mut x = -1.5 * peak;
            while x <= 1.5 * peak {
                let y = curve.encode(x);
                assert!((-1.0..=1.0).contains(&y), "encode({x}) = {y}");
                // Odd, to the bit.
                assert_eq!(curve.encode(-x).to_bits(), (-y).to_bits());
                assert_eq!(curve.decode(-y).to_bits(), (-curve.decode(y)).to_bits());
                // Its own inverse inside the peak (the encoded value is
                // rounded to `f32`, and the way back multiplies that step by
                // the curve's slope); past it, the peak.
                let (back, want) = (curve.decode(y), x.clamp(-peak, peak));
                assert!(
                    (back - want).abs() <= 2e-6 * (want.abs() + 1.0 / gain),
                    "gain {gain}, peak {peak}: {x} came back {back}"
                );
                assert!(back.abs() <= peak);
                x += peak / 257.0;
            }
            // Monotonic: a brighter sample never reads darker.
            let mut last = -1.0f32;
            for i in 0..=4000 {
                let y = curve.encode(peak * (i as f32 / 2000.0 - 1.0));
                assert!(y >= last);
                last = y;
            }
            // The ends, zero of either sign, and what is not a number.
            assert_eq!(curve.encode(peak), 1.0);
            assert_eq!(curve.encode(f32::INFINITY), 1.0);
            assert_eq!(curve.encode(f32::NEG_INFINITY), -1.0);
            assert_eq!(curve.decode(1.0), peak);
            assert_eq!(curve.decode(-7.0), -peak);
            assert_eq!(curve.encode(0.0).to_bits(), 0f32.to_bits());
            assert_eq!(curve.encode(-0.0).to_bits(), (-0f32).to_bits());
            assert_eq!(curve.decode(0.0).to_bits(), 0f32.to_bits());
            assert!(curve.encode(f32::NAN).is_nan() && curve.decode(f32::NAN).is_nan());
        }
        // At gain 64, peak 64: white reads 0.50 and 18% grey 0.30.
        let curve = ModelEncoding::Log {
            gain: 64.0,
            peak: 64.0,
        }
        .curve();
        assert!((curve.encode(1.0) - 0.50).abs() < 0.005);
        assert!((curve.encode(0.18) - 0.30).abs() < 0.005);
        // A buffer: what lies past the peak is clamped and counted, a NaN
        // becomes 0 and counts, at any thread count.
        let frame: Vec<f32> = (0..10_000)
            .map(|i| match i % 100 {
                0 => f32::NAN,
                1 => 64.5,
                2 => -100.0,
                // Float noise at the peak is clamped and not counted.
                3 => 64.000_01,
                _ => (i as f32 / 10_000.0) * 80.0 - 16.0,
            })
            .collect();
        let past = frame
            .iter()
            .filter(|v| v.is_nan() || v.abs() - 64.0 > CLIP_TOLERANCE)
            .count() as u64;
        let mut one = frame.clone();
        let mut seven = frame.clone();
        assert_eq!(curve.encode_counted(&mut one, 1), past);
        assert_eq!(curve.encode_counted(&mut seven, 7), past);
        assert!(
            one.iter()
                .zip(&seven)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        );
        assert!(one.iter().all(|v| (-1.0..=1.0).contains(v)));
        assert_eq!((one[0], one[1], one[2], one[3]), (0.0, 1.0, -1.0, 1.0));
        curve.decode_all(&mut one, 3);
        assert_eq!((one[1], one[2]), (64.0, -64.0));
    }

    #[test]
    fn a_model_space_is_checked_and_stated_by_field() {
        let space = |gain, peak| ModelSpace::PixlRgb {
            encoding: ModelEncoding::Log { gain, peak },
        };
        let bad = |s: ModelSpace| match s.validate("enhance[0].model_space") {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("{other:?}"),
        };
        for gain in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                bad(space(gain, 64.0)),
                "enhance[0].model_space.encoding.gain"
            );
        }
        for peak in [0.0, 0.999, -4.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                bad(space(64.0, peak)),
                "enhance[0].model_space.encoding.peak"
            );
        }
        assert!(space(1e-3, 1.0).validate("x").is_ok());
        assert!(ModelSpace::Srgb.validate("x").is_ok());
        // The ranges, and where a kind does not take the curve.
        assert_eq!(ModelSpace::Srgb.range(), (0.0, 1.0));
        assert_eq!(space(64.0, 64.0).range(), (-1.0, 1.0));
        assert!(
            ModelSpace::Srgb
                .encoded_only("upscaler.model_space", "an upscaler")
                .is_ok()
        );
        match space(64.0, 64.0).encoded_only("upscaler.model_space", "an upscaler") {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert_eq!(field, "upscaler.model_space")
            }
            other => panic!("{other:?}"),
        }
        // What a graph states, read back; anything else is no statement.
        for s in [ModelSpace::Srgb, space(64.0, 64.0), space(0.1, 2.5)] {
            assert_eq!(ModelSpace::from_json(&s.json()), Some(s));
        }
        assert_eq!(ModelSpace::Srgb.json(), "\"Srgb\"");
        assert_eq!(
            space(64.0, 64.0).json(),
            r#"{"PixlRgb":{"encoding":{"Log":{"gain":64.0,"peak":64.0}}}}"#
        );
        for text in [
            "",
            "Srgb",
            "\"srgb\"",
            r#"{"PixlRgb":{}}"#,
            r#"{"PixlRgb":{"encoding":{"Log":{"gain":64.0}}}}"#,
            r#"{"PixlRgb":{"encoding":{"Pq":{}}}}"#,
            r#"{"PixlRgb":{"encoding":{"Log":{"gain":"64","peak":64}}}}"#,
        ] {
            assert_eq!(ModelSpace::from_json(text), None, "{text}");
        }
        // A whole number is the same statement.
        assert_eq!(
            ModelSpace::from_json(r#"{"PixlRgb":{"encoding":{"Log":{"gain":64,"peak":64}}}}"#),
            Some(space(64.0, 64.0))
        );
    }

    #[test]
    fn model_inputs_are_checked_by_field() {
        let bad = |m: ModelInput| match m.validate("up.tiling") {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("{other:?}"),
        };
        assert_eq!(
            bad(ModelInput::Dynamic {
                tile: 16,
                overlap: 0,
                multiple: 1
            }),
            "up.tiling.tile"
        );
        assert_eq!(
            bad(ModelInput::Dynamic {
                tile: 64,
                overlap: 32,
                multiple: 1
            }),
            "up.tiling.overlap"
        );
        assert_eq!(
            bad(ModelInput::Fixed {
                width: 64,
                height: 64,
                overlap: 17
            }),
            "up.tiling.overlap"
        );
        assert!(
            ModelInput::Fixed {
                width: 128,
                height: 128,
                overlap: 32
            }
            .validate("x")
            .is_ok()
        );
        // Overlaps whose double/quadruple wraps u32 must still refuse by
        // field (in release they used to validate, then underflow layout).
        assert_eq!(
            bad(ModelInput::Dynamic {
                tile: 32,
                overlap: 1 << 31,
                multiple: 1
            }),
            "up.tiling.overlap"
        );
        assert_eq!(
            bad(ModelInput::Fixed {
                width: 64,
                height: 64,
                overlap: 1 << 30
            }),
            "up.tiling.overlap"
        );
    }
}
