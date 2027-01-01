//! Concept segmentation (SAM 3): every instance of a noun phrase ("red
//! car", "yellow school bus") on a frame, each with its mask, box and score.
//!
//! SAM 3 (facebookresearch/sam3 at `2345a4ad109ac29c569da749c91d84f10dc08c40`)
//! is three graphs once exported. Its **image encoder** is a prompt encoder
//! as SAM 2.1's is: [`prompt_embedding`](super::prompt::prompt_embedding)
//! runs it once per frame and the caller keeps the embedding. SAM 3's own
//! processor (`sam3/model/sam3_image_processor.py`) stretches the frame to
//! 1008², scales it to `0..=1` and normalises with mean and std 0.5, so its
//! `PromptEncoder` is `Stretch` to `1008 × 1008`, `Unit`, mean and std 0.5 on
//! every channel. Its **text encoder** takes the prompt as CLIP BPE tokens
//! ([`ClipBpe`], 32 a prompt) and answers features the decoder takes. Its
//! **decoder** (the DETR-style grounding head with SAM 3's presence head)
//! takes the image's features, the text's, and optionally exemplar boxes,
//! and answers for each of its queries a logit, a box and a mask, and one
//! presence logit for the prompt as a whole.
//!
//! [`segment_concept`] runs the text encoder and the decoder on an
//! embedding, as `segment_prompt` runs SAM 2.1's decoder:
//!
//! ```text
//! tokens   = [49406] + bpe(clean(text)) + [49407], zero-padded to 32
//! score_q  = sigmoid(logit_q) × sigmoid(presence)      upstream's own product
//! kept     = { q : score_q ≥ min_score }, best first (ties: query order),
//!            at most max_instances
//! box_q    = cxcywh on the grid → (x, y, w, h) of the frame, clipped to it
//! plane_q  = activation(mask_q), cut to the frame and brought to its size
//! ```
//!
//! Nothing is chosen for the caller: the threshold, the cap and the
//! activation are stated (upstream's processor keeps 0.5 and a sigmoid). The
//! tensor names are the caller's, read off the export, since SAM 3 exports
//! differ; what each input's element type is (int64, int32, bool, float) is
//! read off the model, not assumed. An export whose inputs PIXL would not
//! feed in full is refused by name before it runs.
//!
//! SAM 3 and EfficientSAM3 EV-M have run through this against upstream on
//! the same pixels (`tests/segment_concept.rs`, ignored: the weights are
//! on-demand downloads; the roster's `measured` records the figures), and the
//! tokenizer is held to upstream's output in `clip_bpe`'s tests.
//! `docs/ai/sam3.md` says what an export must look like.

use std::sync::Arc;

use super::clip_bpe::ClipBpe;
use super::embedding::{EmbeddingProvenance, PromptEmbedding};
use super::segment::{
    Activation, PlanePng, PlaneUpsample, plane_size, validate_bounds_at, validate_plane_longest,
};
use super::session::ModelSession;
use super::{ModelIdentity, ModelRan, ModelRef};
use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::framing::CropRect;

/// SAM 3's text encoder, described.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ConceptTextEncoder {
    /// The encoder's file and where it runs.
    pub model: ModelRef,
    /// CLIP's gzipped merges file, `bpe_simple_vocab_16e6.txt.gz`
    /// (SAM 3's `sam3/assets/`; sha256 `924691ac…6804a`).
    pub tokenizer_path: String,
    /// Tokens a prompt: SAM 3's text encoder takes 32. `2..=256`.
    pub context_length: u32,
    /// The token input, `[1, context_length]`, int64 or int32 as the model
    /// declares.
    pub tokens: String,
    /// An attention-mask input, if the export takes one: 1 (or true) where
    /// a token is not padding, `[1, context_length]`, of the element type
    /// the model declares.
    pub attention_mask: Option<String>,
    /// The outputs the decoder takes, by name — fed to it under the same
    /// names. At least one, each once.
    pub outputs: Vec<String>,
}

/// How exemplar boxes are laid out: SAM 3's own geometry encoder takes them
/// sequence first (`[boxes, 1, 4]` and labels `[boxes, 1]`); an export may
/// have moved the batch first (`[1, boxes, 4]`, `[1, boxes]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum BoxLayout {
    /// `[boxes, 1, 4]` and labels `[boxes, 1]`: SAM 3's own.
    SequenceFirst,
    /// `[1, boxes, 4]` and labels `[1, boxes]`.
    BatchFirst,
}

/// The decoder's exemplar inputs.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ExemplarInputs {
    /// Boxes as cx, cy, w, h in fractions of the encoder's grid, `f32`.
    pub boxes: String,
    /// 1 (true) for a positive exemplar, 0 (false) for a negative one, of
    /// the element type the model declares.
    pub labels: String,
    /// Which axis comes first in the box and label tensors.
    pub layout: BoxLayout,
    /// A box-slot mask, `[1, K]`: 1 (true) where a slot is padding, of the
    /// element type the model declares. An export traced with a fixed number
    /// of slots takes one (a traced graph keeps the box count it was traced
    /// with: PIXL's `export_sam3.py` gives the decoder K slots and this
    /// mask). When it is named, the box axis is the K the model declares:
    /// the exemplars fill the first slots, every spare slot holds a centred
    /// box, masked, and a prompt with more than K is refused on
    /// `prompt.exemplars`. Upstream's geometry encoder leaves a masked slot
    /// out of its attention: K slots with the spare ones masked answer what
    /// the real count does, to float rounding (`export_sam3.py`'s check).
    #[serde(default)]
    pub mask: Option<String>,
}

/// SAM 3's decoder, described: the file, the encoder it pairs with, its
/// inputs beyond the embedding's tensors and the text encoder's outputs,
/// and its four outputs.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ConceptDecoder {
    /// The decoder's file and where it runs.
    pub model: ModelRef,
    /// The image encoder this decoder was made with, as
    /// `PromptDecoder::encoder`.
    pub encoder: ModelIdentity,
    /// Required when the decoder takes exemplar boxes (refused by
    /// `decoder.exemplars` when it does and they are not named). With no
    /// exemplars in the prompt, zero boxes are fed, as upstream's dummy
    /// prompt is.
    pub exemplars: Option<ExemplarInputs>,
    /// `[1, Q, 1]` or `[1, Q]`: each query's detection logit.
    pub logits: String,
    /// `[1, Q, 4]`: each query's box, cx, cy, w, h in fractions of the grid.
    pub boxes: String,
    /// `[1, Q, h, w]`: each query's mask logits over the whole grid.
    pub masks: String,
    /// `[1, 1]` or `[1]`: the presence logit (is the concept in the picture
    /// at all).
    pub presence: String,
}

/// An exemplar: a box around an instance of what is meant (positive) or of
/// what is not (negative).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ConceptExemplar {
    /// In fractions of the frame, inside `0..=1` and not empty.
    pub rect: CropRect,
    /// True when the box holds an instance of what is meant, false for what
    /// is not.
    pub positive: bool,
}

/// What to find.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ConceptPrompt {
    /// A short noun phrase, 1 to 1000 bytes. SAM 3's own code prompts with
    /// "visual" when only exemplars are given; the caller states it.
    pub text: String,
    /// At most 16.
    pub exemplars: Vec<ConceptExemplar>,
}

/// A concept on an embedding.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ConceptSegmentRequest {
    /// From `prompt_embedding` with SAM 3's image encoder; required. Never
    /// part of a preset.
    #[serde(skip)]
    pub embedding: Option<Arc<PromptEmbedding>>,
    /// The text encoder, described.
    pub text_encoder: ConceptTextEncoder,
    /// The decoder, described.
    pub decoder: ConceptDecoder,
    /// What to find.
    pub prompt: ConceptPrompt,
    /// Keep an instance whose score (above) is at least this, `0..=1`
    /// (upstream's processor: 0.5).
    pub min_score: f32,
    /// Return at most this many, the best first, `1..=1024`.
    pub max_instances: u32,
    /// How the mask logits become `0..=1` (SAM 3: `Sigmoid`).
    pub activation: Activation,
    /// How each mask reaches the frame.
    pub upsample: PlaneUpsample,
    /// Report each instance's bounds of samples at or above this, as
    /// `SegmentRequest::bounds_at`.
    pub bounds_at: Option<f32>,
    /// How each mask's PNG is compressed.
    pub png: PlanePng,
    /// Scoped threads for PIXL's own pixel work, `1..=1024`.
    pub threads: u32,
    /// As `PromptSegmentRequest::plane_longest`.
    pub plane_longest: Option<u32>,
    /// Models the caller has loaded, for either model. Never part of a
    /// preset.
    #[serde(skip)]
    pub sessions: Vec<Arc<ModelSession>>,
    /// Checked before each model loads and runs (`model`) and between the
    /// planes (`planes`). Never part of a preset.
    #[serde(skip)]
    pub cancel: Option<Arc<crate::cancel::CancelToken>>,
}

/// One instance found.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConceptInstance {
    /// Its query's index in the decoder's answer.
    pub query: u32,
    /// `sigmoid(logit) × sigmoid(presence)`.
    pub score: f32,
    /// `sigmoid(logit)` alone.
    pub detection: f32,
    /// The decoder's box, in fractions of the frame, clipped to it.
    pub rect: CropRect,
    /// The mask as `PromptPlane::png` is: one channel, 16 bits.
    pub png: Vec<u8>,
    /// The mask's mean, `0..=1`.
    pub coverage: f64,
    /// The lowest mask logit over the grid pixels the frame covers, before
    /// the activation.
    pub raw_min: f32,
    /// The highest such logit.
    pub raw_max: f32,
    /// Samples clamped into `0..=1` after the activation and the upsample.
    pub clamped: u64,
    /// The smallest rectangle, in frame pixels, holding every sample at or
    /// above `bounds_at`; `None` when nothing is, or without `bounds_at`.
    pub bounds: Option<MaskBounds>,
}

/// What a concept found.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct ConceptSegmentReport {
    /// Best first. Empty is an answer: nothing scored `min_score`.
    pub instances: Vec<ConceptInstance>,
    /// `sigmoid(presence)`: how sure the decoder is the concept is there.
    pub presence: f32,
    /// The queries the decoder answered.
    pub queries: u32,
    /// The tokens the text encoder was fed.
    pub tokens: Vec<i64>,
    /// The frame's width in pixels.
    pub frame_width: u32,
    /// The frame's height in pixels.
    pub frame_height: u32,
    /// Every mask's width in pixels.
    pub plane_width: u32,
    /// Every mask's height in pixels.
    pub plane_height: u32,
    /// The text encoder that ran.
    pub text_model: ModelRan,
    /// The decoder that ran.
    pub model: ModelRan,
    /// Building the sessions, in milliseconds; 0 on callers' sessions.
    pub model_load_ms: u64,
    /// Running the text encoder, in milliseconds.
    pub text_ms: u64,
    /// Running the decoder, in milliseconds.
    pub model_ms: u64,
    /// Activation, upsampling and PNG encoding of every mask, in
    /// milliseconds.
    pub planes_ms: u64,
}

const MAX_EXEMPLARS: usize = 16;

fn name_ok(field: &str, name: &str) -> Result<(), PixlError> {
    if name.is_empty() {
        return Err(PixlError::invalid(field, "must name a tensor of the model"));
    }
    Ok(())
}

impl ConceptTextEncoder {
    fn validate(&self) -> Result<(), PixlError> {
        let f = "text_encoder";
        self.model.validate(&format!("{f}.model"))?;
        if self.tokenizer_path.is_empty() {
            return Err(PixlError::invalid(
                &format!("{f}.tokenizer_path"),
                "name CLIP's bpe_simple_vocab_16e6.txt.gz",
            ));
        }
        if !(2..=256).contains(&self.context_length) {
            return Err(PixlError::invalid(
                &format!("{f}.context_length"),
                format!("must be 2–256 (SAM 3: 32), got {}", self.context_length),
            ));
        }
        name_ok(&format!("{f}.tokens"), &self.tokens)?;
        if let Some(m) = &self.attention_mask {
            name_ok(&format!("{f}.attention_mask"), m)?;
            if *m == self.tokens {
                return Err(PixlError::invalid(
                    &format!("{f}.attention_mask"),
                    format!("`{m}` is {f}.tokens already"),
                ));
            }
        }
        if self.outputs.is_empty() {
            return Err(PixlError::invalid(
                &format!("{f}.outputs"),
                "name at least one output the decoder takes",
            ));
        }
        for (i, n) in self.outputs.iter().enumerate() {
            if n.is_empty() || self.outputs[..i].contains(n) {
                return Err(PixlError::invalid(
                    &format!("{f}.outputs[{i}]"),
                    format!("`{n}` must be a non-empty output name, named once"),
                ));
            }
        }
        Ok(())
    }
}

impl ConceptDecoder {
    fn validate(&self) -> Result<(), PixlError> {
        let f = "decoder";
        self.model.validate(&format!("{f}.model"))?;
        self.encoder.validate(&format!("{f}.encoder"))?;
        let mut names = vec![
            ("logits", self.logits.as_str()),
            ("boxes", self.boxes.as_str()),
            ("masks", self.masks.as_str()),
            ("presence", self.presence.as_str()),
        ];
        if let Some(e) = &self.exemplars {
            names.push(("exemplars.boxes", e.boxes.as_str()));
            names.push(("exemplars.labels", e.labels.as_str()));
            if let Some(m) = &e.mask {
                names.push(("exemplars.mask", m.as_str()));
            }
        }
        for (i, (what, n)) in names.iter().enumerate() {
            name_ok(&format!("{f}.{what}"), n)?;
            if let Some((other, _)) = names[..i].iter().find(|(_, m)| m == n) {
                return Err(PixlError::invalid(
                    &format!("{f}.{what}"),
                    format!("`{n}` is {f}.{other} already"),
                ));
            }
        }
        Ok(())
    }
}

impl ConceptPrompt {
    fn validate(&self) -> Result<(), PixlError> {
        if self.text.trim().is_empty() || self.text.len() > 1000 {
            return Err(PixlError::invalid(
                "prompt.text",
                "must be a noun phrase of 1 to 1000 bytes (with only exemplars, SAM 3's own code says \"visual\")",
            ));
        }
        if self.exemplars.len() > MAX_EXEMPLARS {
            return Err(PixlError::invalid(
                "prompt.exemplars",
                format!(
                    "{} exemplars; a prompt takes at most {MAX_EXEMPLARS}",
                    self.exemplars.len()
                ),
            ));
        }
        for (i, e) in self.exemplars.iter().enumerate() {
            let r = e.rect;
            let ok = [r.x, r.y, r.width, r.height].iter().all(|v| v.is_finite())
                && r.x >= 0.0
                && r.y >= 0.0
                && r.width > 0.0
                && r.height > 0.0
                && r.x + r.width <= 1.0
                && r.y + r.height <= 1.0;
            if !ok {
                return Err(PixlError::invalid(
                    &format!("prompt.exemplars[{i}].rect"),
                    format!(
                        "must be a non-empty box inside the frame (fractions, 0..=1), got x {} y {} width {} height {}",
                        r.x, r.y, r.width, r.height
                    ),
                ));
            }
        }
        Ok(())
    }
}

impl ConceptSegmentRequest {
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
                "a concept needs the embedding prompt_embedding made of the frame with SAM 3's image encoder",
            ));
        };
        self.text_encoder.validate()?;
        self.decoder.validate()?;
        let made: &EmbeddingProvenance = embedding.provenance_ref();
        if made.encoder != self.decoder.encoder {
            return Err(PixlError::invalid(
                "decoder.encoder",
                format!(
                    "the decoder pairs with encoder {}, and the embedding was made by encoder {}",
                    self.decoder.encoder, made.encoder
                ),
            ));
        }
        self.prompt.validate()?;
        if !self.prompt.exemplars.is_empty() && self.decoder.exemplars.is_none() {
            return Err(PixlError::invalid(
                "decoder.exemplars",
                "the prompt has exemplar boxes, and the decoder's exemplar inputs are not named",
            ));
        }
        if !(self.min_score.is_finite() && (0.0..=1.0).contains(&self.min_score)) {
            return Err(PixlError::invalid(
                "min_score",
                format!("must be 0..=1 (upstream: 0.5), got {}", self.min_score),
            ));
        }
        if !(1..=1024).contains(&self.max_instances) {
            return Err(PixlError::invalid(
                "max_instances",
                format!("must be 1–1024, got {}", self.max_instances),
            ));
        }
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
            &[
                (&self.text_encoder.model, "text_encoder.model".to_string()),
                (&self.decoder.model, "decoder.model".to_string()),
            ],
        )?;
        Ok(embedding)
    }
}

/// Find every instance of a concept on an embedding's frame (above).
/// Refused by field before a model loads; an ONNX model is `NotImplemented`
/// without the `enhance` feature.
pub fn segment_concept(request: ConceptSegmentRequest) -> Result<ConceptSegmentReport, PixlError> {
    request.validate()?;
    run::decode(request)
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// The kept queries: score at least `min`, best first, ties by index, at
/// most `cap`. NaN scores are never kept.
fn keep(scores: &[f32], min: f32, cap: usize) -> Vec<usize> {
    let mut kept: Vec<usize> = (0..scores.len()).filter(|&q| scores[q] >= min).collect();
    kept.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
    kept.truncate(cap);
    kept
}

/// A grid box (cx, cy, w, h in fractions of the grid) in fractions of the
/// frame, clipped to it; `grid` the grid's size and `content` where the frame
/// sits on it.
fn grid_box_to_frame(b: [f32; 4], grid: (u32, u32), content: super::segment::GridRect) -> CropRect {
    let (gw, gh) = (grid.0 as f32, grid.1 as f32);
    let to_x = |u: f32| ((u * gw - content.x as f32) / content.width as f32).clamp(0.0, 1.0);
    let to_y = |v: f32| ((v * gh - content.y as f32) / content.height as f32).clamp(0.0, 1.0);
    let (x0, x1) = (to_x(b[0] - 0.5 * b[2]), to_x(b[0] + 0.5 * b[2]));
    let (y0, y1) = (to_y(b[1] - 0.5 * b[3]), to_y(b[1] + 0.5 * b[3]));
    CropRect {
        x: x0,
        y: y0,
        width: (x1 - x0).max(0.0),
        height: (y1 - y0).max(0.0),
    }
}

/// A frame box as the decoder takes an exemplar: cx, cy, w, h in fractions
/// of the grid.
fn frame_box_to_grid(r: CropRect, grid: (u32, u32), content: super::segment::GridRect) -> [f32; 4] {
    let (gw, gh) = (grid.0 as f32, grid.1 as f32);
    let x0 = (content.x as f32 + r.x * content.width as f32) / gw;
    let x1 = (content.x as f32 + (r.x + r.width) * content.width as f32) / gw;
    let y0 = (content.y as f32 + r.y * content.height as f32) / gh;
    let y1 = (content.y as f32 + (r.y + r.height) * content.height as f32) / gh;
    [0.5 * (x0 + x1), 0.5 * (y0 + y1), x1 - x0, y1 - y0]
}

mod run {
    use std::time::Instant;

    use half::f16;

    use super::*;
    use crate::ai::TensorElement;
    use crate::ai::frame::{self, Answer, FullLuma, GuideRef};
    use crate::ai::port::{ElementType, Tensor, TensorData};
    use crate::ai::runtime::{LoadedModel, names, run_until_cancelled, stage};
    use crate::ai::session::{Sessions, acquire};
    use crate::cancel::Cancel;

    /// The declared element type and shape of input `name`.
    fn input_of(
        session: &LoadedModel,
        name: &str,
        field: &str,
    ) -> Result<(ElementType, Vec<i64>), PixlError> {
        let inputs = session.inputs();
        let Some(i) = inputs.iter().find(|i| i.name == name) else {
            return Err(PixlError::invalid(
                field,
                format!(
                    "the model has no input `{name}`; its inputs are {}",
                    names(inputs)
                ),
            ));
        };
        Ok((i.element.clone(), i.dims()))
    }

    /// A declared shape (−1 or 0 a dynamic axis) against the one PIXL will
    /// feed, refused by `field` naming both.
    fn fits(declared: &[i64], fed: &[usize], name: &str, field: &str) -> Result<(), PixlError> {
        let ok = declared.len() == fed.len()
            && declared
                .iter()
                .zip(fed)
                .all(|(&d, &f)| d <= 0 || d as usize == f);
        if ok {
            Ok(())
        } else {
            Err(PixlError::invalid(
                field,
                format!("the model's `{name}` is declared {declared:?}; PIXL would feed {fed:?}"),
            ))
        }
    }

    /// Integers (0/1 or token ids) as the element type the model declares.
    fn ints(
        name: &str,
        shape: Vec<usize>,
        v: Vec<i64>,
        ty: ElementType,
    ) -> Result<Tensor<'static>, PixlError> {
        let data = match ty {
            ElementType::I64 => TensorData::I64(v.into()),
            ElementType::I32 => TensorData::I32(v.iter().map(|&x| x as i32).collect()),
            ElementType::Bool => TensorData::Bool(v.iter().map(|&x| x != 0).collect()),
            ElementType::F32 => TensorData::F32(v.iter().map(|&x| x as f32).collect()),
            other @ (ElementType::F16 | ElementType::U8 | ElementType::Other(_)) => {
                return Err(stage(
                    "inspect-model",
                    format!("`{name}` is {other:?}; PIXL feeds it int64, int32, bool or f32"),
                ));
            }
        };
        Ok(Tensor {
            name: name.to_string(),
            shape,
            data,
        })
    }

    pub(super) fn decode(r: ConceptSegmentRequest) -> Result<ConceptSegmentReport, PixlError> {
        let threads = r.threads as usize;
        let cancel = Cancel::of(r.cancel.as_ref());
        let Some(embedding) = r.embedding.as_deref() else {
            return Err(PixlError::invalid("embedding", "missing"));
        };
        let made = embedding.provenance_ref();
        let c = made.content;
        let grid = (made.grid_width, made.grid_height);
        let frame_size = (made.frame_width, made.frame_height);
        let plane = plane_size(frame_size, r.plane_longest)?;
        let te = &r.text_encoder;
        let dec = &r.decoder;
        let sessions = Sessions::of(&r.sessions);

        // The text, to tokens, to features.
        let bpe = ClipBpe::load(&te.tokenizer_path, "text_encoder.tokenizer_path")?;
        let ctx = te.context_length as usize;
        let tokens = bpe.tokens(&r.prompt.text, ctx)?;
        cancel.check("model")?;
        let (mut text_session, text_loaded) =
            acquire(&te.model, sessions, "text_encoder.model", (cancel, "model"))?;
        let (tok_ty, tok_dims) = input_of(&text_session, &te.tokens, "text_encoder.tokens")?;
        fits(
            &tok_dims,
            &[1, ctx],
            &te.tokens,
            "text_encoder.context_length",
        )?;
        let mut feed = vec![ints(&te.tokens, vec![1, ctx], tokens.clone(), tok_ty)?];
        if let Some(m) = &te.attention_mask {
            let (ty, dims) = input_of(&text_session, m, "text_encoder.attention_mask")?;
            fits(&dims, &[1, ctx], m, "text_encoder.context_length")?;
            let mask = tokens.iter().map(|&t| i64::from(t != 0)).collect();
            feed.push(ints(m, vec![1, ctx], mask, ty)?);
        }
        let fed_names: Vec<&str> = std::iter::once(te.tokens.as_str())
            .chain(te.attention_mask.as_deref())
            .collect();
        let extra: Vec<String> = text_session
            .inputs()
            .iter()
            .map(|i| i.name.clone())
            .filter(|n| !fed_names.contains(&n.as_str()))
            .collect();
        if !extra.is_empty() {
            return Err(PixlError::invalid(
                "text_encoder.model",
                format!(
                    "the text encoder also takes {}, which PIXL does not feed",
                    extra.join(", ")
                ),
            ));
        }
        let ran = Instant::now();
        let wanted: Vec<&str> = te.outputs.iter().map(String::as_str).collect();
        // Each goes on to the decoder as it came, in its own element (a text
        // mask is bool, token ids are integers).
        let text_out = run_until_cancelled(&mut text_session, feed, &wanted, cancel, "model")?;
        for t in &text_out {
            if let Some(i) = t.data.non_finite() {
                return Err(stage(
                    "run",
                    format!("`{}` answered a non-finite value at index {i}", t.name),
                ));
            }
        }
        let text_ms = ran.elapsed().as_millis() as u64;
        drop(text_session);

        // The decoder: the embedding's tensors, the text's, the exemplars.
        cancel.check("model")?;
        let (mut session, loaded) =
            acquire(&dec.model, sessions, "decoder.model", (cancel, "model"))?;
        let mut feed: Vec<Tensor<'_>> = Vec::new();
        for (t, values) in made.tensors.iter().zip(embedding.tensors()) {
            feed.push(Tensor {
                name: t.name.clone(),
                shape: t.shape.iter().map(|&d| d as usize).collect(),
                data: TensorData::F32(values.into()),
            });
        }
        for t in text_out {
            if feed.iter().any(|f| f.name == t.name) {
                return Err(PixlError::invalid(
                    "text_encoder.outputs",
                    format!("`{}` is an embedding tensor's name too", t.name),
                ));
            }
            feed.push(t);
        }
        if let Some(ex) = &dec.exemplars {
            let (lab_ty, _) = input_of(&session, &ex.labels, "decoder.exemplars.labels")?;
            let (_, box_dims) = input_of(&session, &ex.boxes, "decoder.exemplars.boxes")?;
            let given = r.prompt.exemplars.len();
            let mut boxes: Vec<f32> = r
                .prompt
                .exemplars
                .iter()
                .flat_map(|e| frame_box_to_grid(e.rect, grid, c))
                .collect();
            let mut labels: Vec<i64> = r
                .prompt
                .exemplars
                .iter()
                .map(|e| i64::from(e.positive))
                .collect();
            // Fixed slots: the exemplars first, then centred boxes, masked.
            let n = match &ex.mask {
                None => given,
                Some(m) => {
                    let (mask_ty, _) = input_of(&session, m, "decoder.exemplars.mask")?;
                    let axis = match ex.layout {
                        BoxLayout::SequenceFirst => 0,
                        BoxLayout::BatchFirst => 1,
                    };
                    let slots = match box_dims.get(axis) {
                        Some(&k) if k > 0 => k as usize,
                        _ => {
                            return Err(PixlError::invalid(
                                "decoder.exemplars.mask",
                                format!(
                                    "`{}` is declared {box_dims:?}: a box-slot mask needs a fixed number of slots on its box axis",
                                    ex.boxes
                                ),
                            ));
                        }
                    };
                    if given > slots {
                        return Err(PixlError::invalid(
                            "prompt.exemplars",
                            format!("{given} exemplars; this decoder has {slots} box slots"),
                        ));
                    }
                    boxes.extend([0.5, 0.5, 0.1, 0.1].repeat(slots - given));
                    labels.resize(slots, 1);
                    let padding: Vec<i64> = (0..slots).map(|s| i64::from(s >= given)).collect();
                    feed.push(ints(m, vec![1, slots], padding, mask_ty)?);
                    slots
                }
            };
            let (bshape, lshape) = match ex.layout {
                BoxLayout::SequenceFirst => (vec![n, 1, 4], vec![n, 1]),
                BoxLayout::BatchFirst => (vec![1, n, 4], vec![1, n]),
            };
            feed.push(Tensor::floats(&ex.boxes, bshape, boxes, TensorElement::F32));
            feed.push(ints(&ex.labels, lshape, labels, lab_ty)?);
        }
        let fed: Vec<&String> = feed.iter().map(|t| &t.name).collect();
        let missing: Vec<String> = session
            .inputs()
            .iter()
            .map(|i| &i.name)
            .filter(|n| !fed.contains(n))
            .map(|n| format!("`{n}`"))
            .collect();
        if !missing.is_empty() {
            return Err(PixlError::invalid(
                "decoder.model",
                format!(
                    "the decoder also takes {}: name them as text_encoder.outputs or decoder.exemplars, or use an export that does not take them",
                    missing.join(", ")
                ),
            ));
        }
        let unknown: Vec<String> = fed
            .iter()
            .filter(|n| !session.inputs().iter().any(|i| i.name == ***n))
            .map(|n| format!("`{n}`"))
            .collect();
        if !unknown.is_empty() {
            return Err(PixlError::invalid(
                "decoder.model",
                format!(
                    "the decoder takes no {}; its inputs are {}",
                    unknown.join(", "),
                    names(session.inputs())
                ),
            ));
        }
        // Each tensor in the element the decoder declares: a float goes to
        // the declared width, and any other element must be the declared one.
        for t in &mut feed {
            let (declared, _) = input_of(&session, &t.name, "decoder.model")?;
            let data = match (&t.data, declared) {
                (TensorData::F32(d), ElementType::F16) => {
                    TensorData::F16(d.iter().map(|&v| f16::from_f32(v)).collect())
                }
                (TensorData::F16(d), ElementType::F32) => {
                    TensorData::F32(d.iter().map(|v| v.to_f32()).collect())
                }
                (d, declared) if d.element() == declared => continue,
                (d, declared) => {
                    return Err(PixlError::invalid(
                        "decoder.model",
                        format!(
                            "the decoder declares `{}` {declared:?}; PIXL would feed {:?}",
                            t.name,
                            d.element()
                        ),
                    ));
                }
            };
            t.data = data;
        }
        for (what, n) in [
            ("logits", &dec.logits),
            ("boxes", &dec.boxes),
            ("masks", &dec.masks),
            ("presence", &dec.presence),
        ] {
            frame::check_float_output(&session, n, &format!("decoder.{what}"))?;
        }
        let ran = Instant::now();
        let mut answers = run_until_cancelled(
            &mut session,
            feed,
            &[&dec.logits, &dec.boxes, &dec.masks, &dec.presence],
            cancel,
            "model",
        )?;
        let (_, presence) = answers.swap_remove(3).into_floats()?;
        let (mdims, planar) = answers.swap_remove(2).into_floats()?;
        let (_, boxes) = answers.swap_remove(1).into_floats()?;
        let (_, logits) = answers.swap_remove(0).into_floats()?;
        let model_ms = ran.elapsed().as_millis() as u64;
        drop(session);
        if mdims.len() != 4 || mdims[0] != 1 || mdims.iter().any(|&d| d < 1) {
            return Err(stage(
                "run",
                format!(
                    "`{}` is shaped {mdims:?}; PIXL reads one prompt's queries, [1, Q, h, w]",
                    dec.masks
                ),
            ));
        }
        let (q, h, w) = (mdims[1] as usize, mdims[2] as usize, mdims[3] as usize);
        if logits.len() != q || boxes.len() != 4 * q || presence.len() != 1 {
            return Err(stage(
                "run",
                format!(
                    "for {q} queries the decoder answered {} logits, {} box values and {} presence values",
                    logits.len(),
                    boxes.len(),
                    presence.len()
                ),
            ));
        }
        // A non-finite box or presence would reach the report as NaN.
        if let Some(i) = boxes.iter().position(|b| !b.is_finite()) {
            return Err(stage(
                "run",
                format!(
                    "`{}` answered a non-finite value for query {}",
                    dec.boxes,
                    i / 4
                ),
            ));
        }
        if !presence[0].is_finite() {
            return Err(stage(
                "run",
                format!("`{}` answered a non-finite presence logit", dec.presence),
            ));
        }
        let present = sigmoid(presence[0]);
        let scores: Vec<f32> = logits.iter().map(|&l| sigmoid(l) * present).collect();
        let kept = keep(&scores, r.min_score, r.max_instances as usize);

        let started = Instant::now();
        frame::finite_answer(&dec.logits, &logits)?;
        frame::finite_answer(&dec.masks, &planar)?;
        let answer = Answer { c: q, w, h, planar };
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
        let mut instances = Vec::with_capacity(kept.len());
        for i in kept {
            cancel.check("planes")?;
            let part = frame::part_of(&answer, &[i], r.activation, grid, c);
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
            let b = [
                boxes[4 * i],
                boxes[4 * i + 1],
                boxes[4 * i + 2],
                boxes[4 * i + 3],
            ];
            instances.push(ConceptInstance {
                query: i as u32,
                score: scores[i],
                detection: sigmoid(logits[i]),
                rect: grid_box_to_frame(b, grid, c),
                png: out.png,
                coverage: out.coverage,
                raw_min,
                raw_max,
                clamped: out.clamped,
                bounds: out.bounds,
            });
        }
        cancel.check("planes")?;
        Ok(ConceptSegmentReport {
            instances,
            presence: present,
            queries: q as u32,
            tokens,
            frame_width: made.frame_width,
            frame_height: made.frame_height,
            plane_width: plane.0,
            plane_height: plane.1,
            text_model: text_loaded.ran,
            model: loaded.ran,
            model_load_ms: text_loaded.load_ms + loaded.load_ms,
            text_ms,
            model_ms,
            planes_ms: started.elapsed().as_millis() as u64,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::segment::GridRect;

    #[test]
    fn scores_are_kept_best_first_with_ties_in_query_order() {
        let s = [0.2, 0.9, f32::NAN, 0.9, 0.6, 0.5];
        assert_eq!(keep(&s, 0.5, 10), vec![1, 3, 4, 5]);
        assert_eq!(keep(&s, 0.5, 2), vec![1, 3]);
        assert!(keep(&s, 0.95, 10).is_empty());
    }

    #[test]
    fn boxes_go_between_the_frame_and_the_grid_and_back() {
        // A 1008² stretch: the frame is the whole grid.
        let grid = (1008, 1008);
        let c = GridRect {
            x: 0,
            y: 0,
            width: 1008,
            height: 1008,
        };
        let r = CropRect {
            x: 0.1,
            y: 0.25,
            width: 0.5,
            height: 0.5,
        };
        let g = frame_box_to_grid(r, grid, c);
        assert!(
            (g[0] - 0.35).abs() < 1e-6 && (g[1] - 0.5).abs() < 1e-6,
            "{g:?}"
        );
        let back = grid_box_to_frame(g, grid, c);
        for (a, b) in [
            (back.x, r.x),
            (back.y, r.y),
            (back.width, r.width),
            (back.height, r.height),
        ] {
            assert!((a - b).abs() < 1e-6, "{back:?}");
        }
        // Past the frame is clipped to it.
        let clipped = grid_box_to_frame([0.95, 0.5, 0.3, 0.2], grid, c);
        assert!((clipped.x + clipped.width - 1.0).abs() < 1e-6);
    }
}
