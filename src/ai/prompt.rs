//! Prompted segmentation: a box or clicks on a frame, a mask back.
//!
//! A prompt segmenter (SAM 2.1 and its family) is two models. Its image
//! encoder is run once per frame by [`prompt_embedding`], which returns a
//! [`PromptEmbedding`] the caller keeps; its decoder is run once per prompt
//! by [`segment_prompt`], which takes the embedding back with a box and
//! foreground and background clicks and answers with candidate masks and the
//! decoder's own estimate of each one's quality. Redrawing a box costs one
//! decoder run, not an encoder run: that is what makes it interactive.
//!
//! Every geometry is the caller's and normalised, as everywhere in PIXL:
//! the box and the clicks are fractions of the oriented (and lens-corrected)
//! frame — the frame `segment` and `convert` with the same orientation and
//! lens describe — and the planes come back at that frame's size, ready to
//! hand to `convert` as a `MaskShape::Raster`. The frame reaches the encoder
//! exactly as a `segment` request describes it (model space, grid, fit,
//! kernel, scaling, tensor), and a prompt reaches the decoder on that grid:
//! a point `(x, y)` of the frame is `(content.x + x × content.width,
//! content.y + y × content.height)` of the grid the encoder was shown.
//!
//! Nothing is chosen for the caller. The decoder answers several candidate
//! masks; [`Candidates`] says which to return, with no default. The planes
//! stay soft: the engine applies the activation the request names and no
//! threshold of its own. Each returned candidate carries the decoder's raw
//! low-resolution logits, which a later call can hand back as
//! `Prompt::mask_input` to refine the same selection with more clicks.
//!
//! A box being dragged wants its mask at the host's preview size, not the
//! frame's: `PromptSegmentRequest::plane_longest` makes the planes there,
//! straight from the decoder's grid. Both calls take a `CancelToken`, which
//! also stops a running model.

use std::sync::Arc;

use super::embedding::{EmbeddingProvenance, PromptEmbedding};
use super::segment::{
    Activation, InputScale, PlanePng, PlaneUpsample, SegmentFit, SegmentSize, plane_size,
    validate_bounds_at, validate_plane_longest,
};
use super::session::ModelSession;
use super::{ModelIdentity, ModelRan, ModelRef, ModelSpace, TensorSpec};
use crate::color::mask::{MaskBounds, Point};
use crate::error::PixlError;
use crate::framing::CropRect;
use crate::request::Resampler;

/// A prompt segmenter's image encoder, described as a fixed-class segmenter
/// is: the frame is shown to it once, whole, moved into `model_space`
/// (clipped into `0..=1`, or `−1..=1` through the curve of
/// `ModelSpace::PixlRgb`, and counted), resized onto the grid `size` and
/// `fit` describe with `resampler` (clipped again), divided as `scale` says,
/// the letterbox (if any) filled, and packed through `input`'s mean and std.
/// SAM 2.1 stretches the frame to 1024², `Unit`, ImageNet's mean and std.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PromptEncoder {
    /// The encoder's file and where it runs.
    pub model: ModelRef,
    /// The encoding the frame is moved into.
    pub model_space: ModelSpace,
    /// The image tensor, the encoder's only input.
    pub input: TensorSpec,
    /// How samples are divided before `input`'s mean and std.
    pub scale: InputScale,
    /// The grid the frame is resized onto.
    pub size: SegmentSize,
    /// How the frame is placed on the grid.
    pub fit: SegmentFit,
    /// The kernel that takes the frame onto the grid. `Resampler::Ai` is
    /// refused.
    pub resampler: Resampler,
    /// The encoder outputs the embedding keeps, by name — at least one, each
    /// once. The decoder is fed each under the same name.
    pub embedding: Vec<String>,
}

/// A prompt segmenter's decoder, described: the file, the encoder it pairs
/// with, and the names of its prompt inputs and its outputs. It is fed every
/// embedding tensor under its own name, and these four:
///
/// * `point_coords` `[1, N, 2]` — the points on the encoder's grid, `x` then
///   `y`, in grid pixels; the box's two corners first, then the clicks;
/// * `point_labels` `[1, N]` — 2 and 3 for the box's top-left and
///   bottom-right corners, 1 for a foreground click, 0 for a background one;
/// * `mask_input` `[1, 1, h, w]` — a previous answer's logits, or zeros;
/// * `has_mask_input` `[1]` — 1 with a previous answer, else 0.
///
/// All `f32`. It answers `masks` `[1, K, h', w']` — K candidates covering
/// the encoder's whole grid — and `iou_predictions` `[1, K]`. Any other
/// input is refused, as is a padding point: SAM 2.1's graph adds its own.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PromptDecoder {
    /// The decoder's file and where it runs.
    pub model: ModelRef,
    /// The encoder this decoder was made with. An embedding records its
    /// encoder's identity; a decode against an embedding from another
    /// encoder is refused, since decoders of different encoders take tensors
    /// of the same shapes.
    pub encoder: ModelIdentity,
    /// The name of the points input.
    pub point_coords: String,
    /// The name of the point labels input.
    pub point_labels: String,
    /// The name of the previous-logits input.
    pub mask_input: String,
    /// The name of the input that says whether `mask_input` holds a previous
    /// answer.
    pub has_mask_input: String,
    /// The name of the masks output.
    pub masks: String,
    /// The name of the predicted IoU output.
    pub iou_predictions: String,
}

/// What the caller is pointing at: a box, clicks, or both — at least one.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Prompt {
    /// A box around the subject, in fractions of the frame, inside
    /// `0..=1` and not empty.
    pub rect: Option<CropRect>,
    /// Clicks in fractions of the frame, `0..=1`; at most 64.
    pub points: Vec<PromptPoint>,
    /// A previous answer's `logits` (one candidate's, `logits_width ×
    /// logits_height`), to refine that selection. Never part of a preset;
    /// the Node binding takes it as a `Float32Array` beside the request.
    #[serde(skip)]
    pub mask_input: Option<Vec<f32>>,
}

/// A click.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PromptPoint {
    /// Where the click is, in fractions of the frame.
    pub at: Point,
    /// Whether it is on the subject or off it.
    pub label: PointLabel,
}

/// Whether a click is on the subject or off it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PointLabel {
    /// Part of what to select (label 1).
    Foreground,
    /// Not part of it (label 0).
    Background,
}

/// Which of the decoder's candidate masks to return. No default: the
/// decoder's own quality estimate is a number, not a decision.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Candidates {
    /// Every one, in the decoder's order, each with its predicted IoU.
    All,
    /// The one at this index (refused by `candidates` past the last).
    Index(u32),
    /// The one with the highest predicted IoU (the lowest index on a tie; a
    /// non-finite value never wins).
    HighestPredictedIou,
}

/// A prompt on an embedding.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PromptSegmentRequest {
    /// From `prompt_embedding` or `PromptEmbedding::from_bytes`; required
    /// (refused by `embedding` when missing). Never part of a preset; the
    /// Node binding takes it beside the request.
    #[serde(skip)]
    pub embedding: Option<Arc<PromptEmbedding>>,
    /// The decoder, described.
    pub decoder: PromptDecoder,
    /// What is being pointed at.
    pub prompt: Prompt,
    /// Which candidate masks to return.
    pub candidates: Candidates,
    /// How the decoder's logits become `0..=1` (SAM: `Sigmoid`).
    pub activation: Activation,
    /// How each plane reaches the frame's resolution. `Guided` needs an
    /// embedding made with `guide: true`.
    pub upsample: PlaneUpsample,
    /// Report each plane's bounds at this threshold (`0 < t ≤ 1`), as
    /// `SegmentRequest::bounds_at` does.
    pub bounds_at: Option<f32>,
    /// How each plane's PNG is compressed.
    pub png: PlanePng,
    /// Scoped threads for PIXL's own pixel work, `1..=1024`; every plane is
    /// bit-identical at any count.
    pub threads: u32,
    /// Models the caller has loaded: the decoder runs on the session whose
    /// `ModelRef` equals `decoder.model` exactly. Never part of a preset.
    #[serde(skip)]
    pub sessions: Vec<Arc<ModelSession>>,
    /// Make the planes at this longer side instead of the frame's, as
    /// `SegmentRequest::plane_longest` does: the frame's aspect, straight
    /// from the decoder's grid — a live box's mask at a preview's size. A
    /// `Guided` upsample follows the embedding's luminance resized to that
    /// size on every call. `1..=` the embedding's longer side (refused by
    /// `plane_longest` above it, before the decoder loads); `None` is the
    /// frame's size. Bounds stay in frame pixels.
    pub plane_longest: Option<u32>,
    /// Stops the call when cancelled, from any thread: checked before the
    /// decoder loads and before it runs (`model`) and between the planes
    /// (`planes`); a running decoder is stopped through ONNX Runtime's
    /// terminate flag. Never part of a preset.
    #[serde(skip)]
    pub cancel: Option<Arc<crate::cancel::CancelToken>>,
}

/// One point as the decoder was fed it.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct FedPoint {
    /// On the encoder's grid, in grid pixels.
    pub x: f32,
    /// The point's row on the encoder's grid, in grid pixels.
    pub y: f32,
    /// 2 / 3 a box corner, 1 foreground, 0 background.
    pub label: f32,
}

/// One candidate mask.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PromptPlane {
    /// Its index among the decoder's candidates.
    pub candidate: u32,
    /// The decoder's own estimate of its IoU with what was meant.
    pub predicted_iou: f32,
    /// `plane_width × plane_height`, one channel, 16 bits, `round(v ×
    /// 65535)`: a mask raster as it stands.
    pub png: Vec<u8>,
    /// The plane's mean.
    pub coverage: f64,
    /// The logits over the grid pixels the frame covers, before the
    /// activation.
    pub raw_min: f32,
    /// The highest decoder logit, as `raw_min` is the lowest.
    pub raw_max: f32,
    /// Samples clamped into `0..=1` after the activation and the upsample.
    pub clamped: u64,
    /// With `bounds_at`, as `SegmentPlane::bounds`.
    pub bounds: Option<MaskBounds>,
    /// The decoder's raw answer for this candidate, `logits_width ×
    /// logits_height`, row by row: what `Prompt::mask_input` takes back.
    pub logits_width: u32,
    /// Rows of `logits`.
    pub logits_height: u32,
    /// The decoder's logits for this candidate, row by row, `logits_width ×
    /// logits_height`.
    pub logits: Vec<f32>,
}

/// What a prompt found.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct PromptSegmentReport {
    /// The candidates `candidates` chose, in the decoder's order.
    pub planes: Vec<PromptPlane>,
    /// The embedding's frame: every plane's size.
    pub frame_width: u32,
    /// The frame's height in pixels.
    pub frame_height: u32,
    /// The decoder that ran.
    pub model: ModelRan,
    /// The points as fed, box corners first.
    pub fed: Vec<FedPoint>,
    /// A previous answer was fed back.
    pub mask_input: bool,
    /// Building the session; 0 on a caller's `ModelSession`.
    pub model_load_ms: u64,
    /// On a caller's `ModelSession`, how long the call waited for it.
    pub session_wait_ms: Option<u64>,
    /// Running the decoder, in milliseconds.
    pub model_ms: u64,
    /// Activation, upsampling and encoding, every plane.
    pub planes_ms: u64,
    /// Every plane's size: the frame's, or `plane_longest`'s.
    pub plane_width: u32,
    /// Every plane's height in pixels.
    pub plane_height: u32,
}

impl PromptEncoder {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        self.model.validate(&format!("{field}.model"))?;
        self.model_space.validate(&format!("{field}.model_space"))?;
        self.input.validate(&format!("{field}.input"))?;
        if self.resampler == Resampler::Ai {
            return Err(PixlError::invalid(
                &format!("{field}.resampler"),
                "the frame is taken down to the model's grid with a kernel — name one",
            ));
        }
        super::grid::validate(self.size, self.fit, field)?;
        if self.embedding.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.embedding"),
                "name at least one encoder output to keep",
            ));
        }
        for (i, name) in self.embedding.iter().enumerate() {
            if name.is_empty() || self.embedding[..i].contains(name) {
                return Err(PixlError::invalid(
                    &format!("{field}.embedding[{i}]"),
                    format!("`{name}` must be a non-empty output name, named once"),
                ));
            }
        }
        Ok(())
    }
}

impl PromptDecoder {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        self.model.validate(&format!("{field}.model"))?;
        self.encoder.validate(&format!("{field}.encoder"))?;
        let names = [
            ("point_coords", &self.point_coords),
            ("point_labels", &self.point_labels),
            ("mask_input", &self.mask_input),
            ("has_mask_input", &self.has_mask_input),
            ("masks", &self.masks),
            ("iou_predictions", &self.iou_predictions),
        ];
        for (i, (what, name)) in names.iter().enumerate() {
            if name.is_empty() {
                return Err(PixlError::invalid(
                    &format!("{field}.{what}"),
                    "must name a tensor of the decoder",
                ));
            }
            if let Some((other, _)) = names[..i].iter().find(|(_, n)| n == name) {
                return Err(PixlError::invalid(
                    &format!("{field}.{what}"),
                    format!("`{name}` is {field}.{other} already"),
                ));
            }
        }
        Ok(())
    }
}

/// The most clicks one prompt takes.
const MAX_POINTS: usize = 64;

impl Prompt {
    fn validate(&self) -> Result<(), PixlError> {
        if self.rect.is_none() && self.points.is_empty() {
            return Err(PixlError::invalid(
                "prompt",
                "give a box (rect), a click (points) or both",
            ));
        }
        if let Some(r) = self.rect {
            let finite = [r.x, r.y, r.width, r.height].iter().all(|v| v.is_finite());
            if !finite
                || r.x < 0.0
                || r.y < 0.0
                || r.width <= 0.0
                || r.height <= 0.0
                || r.x + r.width > 1.0
                || r.y + r.height > 1.0
            {
                return Err(PixlError::invalid(
                    "prompt.rect",
                    format!(
                        "must be a non-empty box inside the frame (fractions, 0..=1), got x {} y {} width {} height {}",
                        r.x, r.y, r.width, r.height
                    ),
                ));
            }
        }
        if self.points.len() > MAX_POINTS {
            return Err(PixlError::invalid(
                "prompt.points",
                format!(
                    "{} clicks; a prompt takes at most {MAX_POINTS}",
                    self.points.len()
                ),
            ));
        }
        for (i, p) in self.points.iter().enumerate() {
            for (axis, v) in [("x", p.at.x), ("y", p.at.y)] {
                if !(v.is_finite() && (0.0..=1.0).contains(&v)) {
                    return Err(PixlError::invalid(
                        &format!("prompt.points[{i}].at.{axis}"),
                        format!("must be a fraction of the frame, 0..=1, got {v}"),
                    ));
                }
            }
        }
        if let Some(m) = &self.mask_input
            && let Some(i) = m.iter().position(|v| !v.is_finite())
        {
            return Err(PixlError::invalid(
                "prompt.mask_input",
                format!("value {i} is {}; logits are finite", m[i]),
            ));
        }
        Ok(())
    }
}

impl PromptSegmentRequest {
    fn validate(&self) -> Result<&PromptEmbedding, PixlError> {
        if !(1..=1024).contains(&self.threads) {
            return Err(PixlError::invalid(
                "threads",
                format!("must be 1–1024, got {}", self.threads),
            ));
        }
        let Some(embedding) = self.embedding.as_deref() else {
            return Err(PixlError::invalid(
                "embedding",
                "a decode needs the embedding prompt_embedding made of the frame",
            ));
        };
        self.decoder.validate("decoder")?;
        let made: &EmbeddingProvenance = embedding.provenance_ref();
        if made.encoder != self.decoder.encoder {
            return Err(PixlError::invalid(
                "decoder.encoder",
                format!(
                    "the decoder pairs with encoder {}, and the embedding was made by encoder {}; decoders of different encoders take tensors of the same shapes, so the answer would be noise",
                    self.decoder.encoder, made.encoder
                ),
            ));
        }
        self.prompt.validate()?;
        self.upsample.validate()?;
        if matches!(self.upsample, PlaneUpsample::Guided { .. }) && !made.guide {
            return Err(PixlError::invalid(
                "upsample",
                "a guided upsample follows the frame's luminance, which this embedding does not keep — make it with guide: true, or resample",
            ));
        }
        validate_bounds_at(self.bounds_at)?;
        validate_plane_longest(self.plane_longest)?;
        plane_size((made.frame_width, made.frame_height), self.plane_longest)?;
        super::session::check(
            &self.sessions,
            &[(&self.decoder.model, "decoder.model".to_string())],
        )?;
        Ok(embedding)
    }
}

/// [`prompt_embedding`] of a frame already read, turned by `orientation`
/// on its way in (recorded in the embedding): `encoder` validated (and its
/// model against `sessions`) before it runs.
#[expect(clippy::too_many_arguments)]
pub(crate) fn embed_frame(
    frame: crate::analysis_frame::LinearFrame,
    orientation: crate::framing::Orientation,
    encoder: &PromptEncoder,
    guide: bool,
    threads: usize,
    limits: Option<&crate::limits::Limits>,
    sessions: &[Arc<super::session::ModelSession>],
    cancel: crate::cancel::Cancel,
) -> Result<PromptEmbedding, PixlError> {
    encoder.validate("encoder")?;
    super::session::check(sessions, &[(&encoder.model, "encoder.model".to_string())])?;
    run::embed(
        frame,
        orientation,
        encoder,
        guide,
        threads,
        limits,
        sessions,
        cancel,
    )
}

/// Run a prompt segmenter's decoder: a box and clicks on an embedding's
/// frame, candidate masks back at the frame's size. Refused by field before
/// the model loads; an ONNX model is `NotImplemented` without the `enhance`
/// feature.
pub fn segment_prompt(request: PromptSegmentRequest) -> Result<PromptSegmentReport, PixlError> {
    request.validate()?;
    run::decode(request)
}

mod run {
    use std::time::Instant;

    use super::*;
    use crate::ai::embedding::{
        EmbeddedGuide, EmbeddedTensor, PromptEmbeddingReport, check_frame_size,
    };
    use crate::ai::frame::{self, Answer, FullLuma, GridIn, GuideRef};
    use crate::ai::port::{ElementType, Tensor, TensorData, TensorInfo};
    use crate::ai::runtime::{LoadedModel, names, run_until_cancelled, stage};
    use crate::ai::session::{Sessions, acquire, identity, stamp_of};
    use crate::ai::{TensorElement, TensorLayout, pack};
    use crate::cancel::Cancel;
    use crate::par;

    #[expect(clippy::too_many_arguments)]
    pub(super) fn embed(
        frame: crate::analysis_frame::LinearFrame,
        orientation: crate::framing::Orientation,
        enc: &PromptEncoder,
        guide: bool,
        threads: usize,
        limits: Option<&crate::limits::Limits>,
        sessions: &[Arc<crate::ai::session::ModelSession>],
        cancel: Cancel,
    ) -> Result<PromptEmbedding, PixlError> {
        let field = "encoder";
        // Before a pixel is shown or a model runs: what cannot be read back
        // is not made.
        check_frame_size(frame.width, frame.height, "inputs")?;
        let sessions = Sessions::of(sessions);
        let shown = frame::show(
            frame,
            GridIn {
                model_space: enc.model_space,
                scale: enc.scale,
                size: enc.size,
                fit: enc.fit,
                resampler: enc.resampler,
                field,
            },
            guide,
            limits,
            threads,
            cancel,
        )?;
        let geo = shown.geo;
        // The digest is taken before the lock, so a call waiting for the
        // session never waits for a hash too. The runtime is loaded first,
        // as `build_session` orders it: a missing runtime is named before a
        // missing model file, here as everywhere else.
        cancel.check("model")?;
        let hashed = match &enc.model {
            ModelRef::Onnx(m) => {
                crate::ai::runtime::load_runtime(&m.runtime_library, "encoder.model")?;
                Some((m, stamp_of(&m.model_path)))
            }
            ModelRef::Client { .. } => None,
        };
        let (encoder, hash_ms) = identity(&enc.model, sessions, "encoder.model")?;
        cancel.check("model")?;

        let (mut session, loaded) =
            acquire(&enc.model, sessions, "encoder.model", (cancel, "model"))?;
        // The provenance digest must describe the file this session was
        // built from: a file replaced between the hash and the load
        // (either side of it) refuses here, as the CoreML compile path
        // already checks after its build.
        if let Some((m, _)) = hashed.filter(|(m, stamp)| stamp_of(&m.model_path) != *stamp) {
            return Err(stage(
                "model",
                format!(
                    "{} changed between its hash and its load, so the embedding's digest would not describe the encoder that ran; load it again (encoder.model)",
                    m.model_path
                ),
            ));
        }
        crate::ai::runtime::check_pinned_space(&session, &enc.model_space, "encoder.model_space")?;
        frame::check_image_input(
            &session,
            &enc.input,
            geo,
            field,
            "a prompt encoder is shown the image alone",
        )?;
        for (i, name) in enc.embedding.iter().enumerate() {
            frame::check_float_output(&session, name, &format!("{field}.embedding[{i}]"))?;
        }
        let (gw, gh) = (geo.gw as usize, geo.gh as usize);
        let shape = match enc.input.layout {
            TensorLayout::Nchw => vec![1usize, 3, gh, gw],
            TensorLayout::Nhwc => vec![1usize, gh, gw, 3],
        };
        let packed = pack(&shown.grid, gw, gh, &enc.input, &[]);
        let feed = vec![Tensor::floats(
            &enc.input.name,
            shape,
            packed,
            enc.input.element,
        )];
        let wanted: Vec<&str> = enc.embedding.iter().map(String::as_str).collect();
        let ran = Instant::now();
        let answers = run_until_cancelled(&mut session, feed, &wanted, cancel, "model")?;
        let mut tensors = Vec::with_capacity(answers.len());
        let mut data = Vec::with_capacity(answers.len());
        for (name, answered) in enc.embedding.iter().zip(answers) {
            let (dims, values) = answered.into_floats()?;
            // Stored in the embedding (and serialised by it, which refuses
            // non-finite values): refuse here, at the run that produced
            // them, not at the byte round-trip.
            frame::finite_answer(name, &values)?;
            if dims.is_empty() || dims.iter().any(|&d| d < 1) {
                return Err(stage("run", format!("`{name}` came back shaped {dims:?}")));
            }
            tensors.push(EmbeddedTensor {
                name: name.clone(),
                shape: dims.iter().map(|&d| d as u32).collect(),
            });
            data.push(values);
        }
        let model_ms = ran.elapsed().as_millis() as u64;
        drop(session);

        let guide = shown.guide.map(|g| {
            let mut full = vec![0u16; g.full.len()];
            par::for_each_run(&mut full, 1, threads, |first, run| {
                for (k, o) in run.iter_mut().enumerate() {
                    *o = (g.full[first + k].clamp(0.0, 1.0) * 65535.0).round() as u16;
                }
            });
            EmbeddedGuide { full, low: g.low }
        });
        Ok(PromptEmbedding::new(
            EmbeddingProvenance {
                encoder,
                frame_width: shown.frame.0,
                frame_height: shown.frame.1,
                orientation,
                lens_applied: shown.lens_applied,
                model_space: shown.space,
                grid_width: geo.gw,
                grid_height: geo.gh,
                content: geo.content,
                tensors,
                guide: guide.is_some(),
            },
            PromptEmbeddingReport {
                model: loaded.ran,
                input_clipped: shown.input_clipped,
                input_divisor: shown.input_divisor,
                grey_as_rgb: shown.grey,
                decode_ms: shown.decode_ms,
                hash_ms,
                model_load_ms: loaded.load_ms,
                session_wait_ms: loaded.wait_ms,
                model_ms,
            },
            data,
            guide,
        ))
    }

    /// The decoder against its description and the embedding: it takes
    /// exactly the embedding's tensors (of fitting shapes) and the four
    /// prompt inputs, all `f32`, `mask_input` of fixed spatial size; it
    /// answers the two named outputs. Returns `mask_input`'s `(h, w)`.
    fn check_decoder(
        session: &LoadedModel,
        dec: &PromptDecoder,
        made: &EmbeddingProvenance,
    ) -> Result<(usize, usize), PixlError> {
        let inputs = session.inputs();
        let prompt = [
            ("point_coords", &dec.point_coords, 3usize),
            ("point_labels", &dec.point_labels, 2),
            ("mask_input", &dec.mask_input, 4),
            ("has_mask_input", &dec.has_mask_input, 1),
        ];
        let float = |t: &TensorInfo| -> Result<(), PixlError> {
            if t.element == ElementType::F32 {
                Ok(())
            } else {
                Err(stage(
                    "inspect-model",
                    format!(
                        "`{}` is {:?}; PIXL feeds a prompt decoder f32",
                        t.name, t.element
                    ),
                ))
            }
        };
        for t in &made.tensors {
            let Some(input) = inputs.iter().find(|i| i.name == t.name) else {
                return Err(PixlError::invalid(
                    "embedding",
                    format!(
                        "the decoder takes no `{}`, which the embedding holds; its inputs are {}",
                        t.name,
                        names(inputs)
                    ),
                ));
            };
            float(input)?;
            let dims = input.dims();
            let fits = dims.len() == t.shape.len()
                && dims
                    .iter()
                    .zip(&t.shape)
                    .all(|(&d, &s)| d == -1 || d == s as i64);
            if !fits {
                return Err(PixlError::invalid(
                    "embedding",
                    format!(
                        "`{}` is {:?} in the embedding, and the decoder takes {dims:?}: this embedding is not this decoder's",
                        t.name, t.shape
                    ),
                ));
            }
        }
        let mut mask_hw = (0, 0);
        for (what, name, rank) in prompt {
            let Some(input) = inputs.iter().find(|i| i.name == *name) else {
                return Err(PixlError::invalid(
                    &format!("decoder.{what}"),
                    format!(
                        "the model has no input `{name}`; its inputs are {}",
                        names(inputs)
                    ),
                ));
            };
            float(input)?;
            let dims = input.dims();
            if dims.len() != rank || (what == "point_coords" && !matches!(dims[2], 2 | -1)) {
                return Err(stage(
                    "inspect-model",
                    format!(
                        "`{name}` ({what}) is shaped {dims:?}; PIXL feeds it {}",
                        match what {
                            "point_coords" => "[1, N, 2]",
                            "point_labels" => "[1, N]",
                            "mask_input" => "[1, 1, h, w]",
                            _ => "[1]",
                        }
                    ),
                ));
            }
            if what == "mask_input" {
                if !matches!(dims[1], 1 | -1) || dims[2] < 1 || dims[3] < 1 {
                    return Err(stage(
                        "inspect-model",
                        format!(
                            "`{name}` is shaped {dims:?}; PIXL feeds one mask plane of a fixed size"
                        ),
                    ));
                }
                mask_hw = (dims[2] as usize, dims[3] as usize);
            }
        }
        // Named inputs are all there; anything else it takes is not fed.
        let others: Vec<String> = inputs
            .iter()
            .map(|i| &i.name)
            .filter(|n| {
                !made.tensors.iter().any(|t| t.name == **n)
                    && !prompt.iter().any(|(_, p, _)| p == n)
            })
            .map(|n| format!("`{n}`"))
            .collect();
        if !others.is_empty() {
            return Err(PixlError::invalid(
                "decoder.model",
                format!(
                    "a prompt decoder takes the embedding's tensors and the four prompt inputs, and this model also takes {}; its inputs are {}",
                    others.join(", "),
                    names(inputs)
                ),
            ));
        }
        frame::check_float_output(session, &dec.masks, "decoder.masks")?;
        frame::check_float_output(session, &dec.iou_predictions, "decoder.iou_predictions")?;
        Ok(mask_hw)
    }

    pub(super) fn decode(r: PromptSegmentRequest) -> Result<PromptSegmentReport, PixlError> {
        let threads = r.threads as usize;
        let cancel = Cancel::of(r.cancel.as_ref());
        let Some(embedding) = r.embedding.as_deref() else {
            return Err(PixlError::invalid("embedding", "missing"));
        };
        let made = embedding.provenance_ref();
        let dec = &r.decoder;
        let c = made.content;
        let frame_size = (made.frame_width, made.frame_height);
        let plane = plane_size(frame_size, r.plane_longest)?;

        cancel.check("model")?;
        let (mut session, loaded) = acquire(
            &dec.model,
            Sessions::of(&r.sessions),
            "decoder.model",
            (cancel, "model"),
        )?;
        let (mh, mw) = check_decoder(&session, dec, made)?;
        let mask = match &r.prompt.mask_input {
            Some(m) if m.len() != mh * mw => {
                return Err(PixlError::invalid(
                    "prompt.mask_input",
                    format!(
                        "holds {} values; the decoder takes a {mw}×{mh} mask, {} values",
                        m.len(),
                        mh * mw
                    ),
                ));
            }
            Some(m) => m.clone(),
            None => vec![0f32; mh * mw],
        };
        let has_mask = r.prompt.mask_input.is_some();

        // The box's corners first, then the clicks, on the grid.
        let gx = |x: f32| c.x as f32 + x * c.width as f32;
        let gy = |y: f32| c.y as f32 + y * c.height as f32;
        let mut fed = Vec::new();
        if let Some(b) = r.prompt.rect {
            fed.push(FedPoint {
                x: gx(b.x),
                y: gy(b.y),
                label: 2.0,
            });
            fed.push(FedPoint {
                x: gx(b.x + b.width),
                y: gy(b.y + b.height),
                label: 3.0,
            });
        }
        for p in &r.prompt.points {
            fed.push(FedPoint {
                x: gx(p.at.x),
                y: gy(p.at.y),
                label: match p.label {
                    PointLabel::Foreground => 1.0,
                    PointLabel::Background => 0.0,
                },
            });
        }
        let n = fed.len();

        // The embedding's own samples, borrowed: a decode copies none of them.
        let mut feed: Vec<Tensor<'_>> = made
            .tensors
            .iter()
            .zip(embedding.tensors())
            .map(|(t, values)| Tensor {
                name: t.name.clone(),
                shape: t.shape.iter().map(|&d| d as usize).collect(),
                data: TensorData::F32(values.into()),
            })
            .collect();
        feed.extend(
            [
                (
                    &dec.point_coords,
                    vec![1, n, 2],
                    fed.iter().flat_map(|p| [p.x, p.y]).collect(),
                ),
                (
                    &dec.point_labels,
                    vec![1, n],
                    fed.iter().map(|p| p.label).collect(),
                ),
                (&dec.mask_input, vec![1, 1, mh, mw], mask),
                (
                    &dec.has_mask_input,
                    vec![1],
                    vec![if has_mask { 1.0 } else { 0.0 }],
                ),
            ]
            .map(|(name, shape, data)| Tensor::floats(name, shape, data, TensorElement::F32)),
        );
        let ran = Instant::now();
        let mut answers = run_until_cancelled(
            &mut session,
            feed,
            &[&dec.masks, &dec.iou_predictions],
            cancel,
            "model",
        )?;
        let (_, iou) = answers.swap_remove(1).into_floats()?;
        let (dims, planar) = answers.swap_remove(0).into_floats()?;
        let model_ms = ran.elapsed().as_millis() as u64;
        drop(session);
        if dims.len() != 4 || dims[0] != 1 || dims.iter().any(|&d| d < 1) {
            return Err(stage(
                "run",
                format!(
                    "`{}` is shaped {dims:?}; PIXL reads one prompt's candidates, [1, K, h, w]",
                    dec.masks
                ),
            ));
        }
        let (k, h, w) = (dims[1] as usize, dims[2] as usize, dims[3] as usize);
        if planar.len() != k * h * w || iou.len() != k {
            return Err(stage(
                "run",
                format!(
                    "the decoder answered {} mask values for {k} candidates of {w}×{h} and {} IoU predictions",
                    planar.len(),
                    iou.len()
                ),
            ));
        }
        frame::finite_answer(&dec.masks, &planar)?;
        let answer = Answer { c: k, w, h, planar };

        // The IoUs are checked where they are reported: All and Index
        // publish them, so a non-finite one refuses there; Highest never
        // lets a non-finite value win (its documented rule), so it is
        // skipped instead of failing the whole decode.
        let chosen: Vec<usize> = match r.candidates {
            Candidates::All => {
                frame::finite_answer(&dec.iou_predictions, &iou)?;
                (0..k).collect()
            }
            Candidates::Index(i) if (i as usize) < k => {
                // Only the reported IoU must be a number.
                frame::finite_answer(&dec.iou_predictions, &iou[i as usize..=i as usize])?;
                vec![i as usize]
            }
            Candidates::Index(i) => {
                return Err(PixlError::invalid(
                    "candidates",
                    format!("the decoder answered {k} candidates; there is no candidate {i}"),
                ));
            }
            Candidates::HighestPredictedIou => {
                let mut best: Option<(usize, f32)> = None;
                for (i, &v) in iou.iter().enumerate() {
                    if v.is_finite() && best.is_none_or(|(_, b)| v > b) {
                        best = Some((i, v));
                    }
                }
                let Some((i, _)) = best else {
                    return Err(stage("run", "every predicted IoU is NaN or infinite"));
                };
                vec![i]
            }
        };

        let started = Instant::now();
        // A guided plane at a preview size follows the embedding's
        // luminance resized to it, once per call.
        let luma = match embedding.guide() {
            Some(g)
                if matches!(r.upsample, PlaneUpsample::Guided { .. }) && plane != frame_size =>
            {
                Some(frame::luma_at(
                    FullLuma::U16(&g.full),
                    frame_size,
                    plane,
                    threads,
                )?)
            }
            _ => None,
        };
        let guide = embedding.guide().map(|g| GuideRef {
            full: match &luma {
                Some(y) => FullLuma::F32(y),
                None => FullLuma::U16(&g.full),
            },
            low: &g.low,
        });
        let n = w * h;
        let mut planes = Vec::with_capacity(chosen.len());
        for i in chosen {
            cancel.check("planes")?;
            let logits = answer.planar[i * n..(i + 1) * n].to_vec();
            let part = frame::part_of(
                &answer,
                &[i],
                r.activation,
                (made.grid_width, made.grid_height),
                c,
            );
            let (raw_min, raw_max) = (part.raw_min, part.raw_max);
            let out = frame::plane_to_frame(
                part,
                r.upsample,
                guide,
                None,
                c,
                frame_size,
                plane,
                r.png,
                r.bounds_at,
                threads,
            )?;
            planes.push(PromptPlane {
                candidate: i as u32,
                predicted_iou: iou[i],
                png: out.png,
                coverage: out.coverage,
                raw_min,
                raw_max,
                clamped: out.clamped,
                bounds: out.bounds,
                logits_width: w as u32,
                logits_height: h as u32,
                logits,
            });
        }
        cancel.check("planes")?;
        Ok(PromptSegmentReport {
            planes,
            frame_width: made.frame_width,
            frame_height: made.frame_height,
            model: loaded.ran,
            fed,
            mask_input: has_mask,
            model_load_ms: loaded.load_ms,
            session_wait_ms: loaded.wait_ms,
            model_ms,
            planes_ms: started.elapsed().as_millis() as u64,
            plane_width: plane.0,
            plane_height: plane.1,
        })
    }
}
