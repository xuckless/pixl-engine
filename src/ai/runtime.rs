//! Every model run, whoever runs it.
//!
//! A model a request names is a [`LoadedModel`]: what it declares, and
//! either ONNX Runtime (`onnx`, behind the `enhance` feature) or a client's
//! own [`ModelRuntime`]. The features see neither: they read the
//! declaration, check it against the caller's [`TensorSpec`]s before a pixel
//! is sent, and run through [`run_until_cancelled`].

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use super::port::{ElementType, ModelDescription, ModelRuntime, Tensor, TensorInfo};
use super::session::{Held, Loaded, Sessions, acquire};
use super::tiling::TileModel;
use super::{
    ModelInput, ModelRan, ModelRef, ModelSpace, TensorElement, TensorLayout, TensorSpec, pack,
    unpack,
};
use crate::cancel::{Cancel, CancelToken};
use crate::error::PixlError;
use crate::request::CoreMlCacheUse;

#[cfg(feature = "enhance")]
pub(crate) use super::onnx::{build_session, load_runtime, runtime_version};
#[cfg(not(feature = "enhance"))]
pub(crate) use without_onnx::{build_session, load_runtime, runtime_version};

/// ONNX Runtime's part of the seam in a build without it: every ONNX model
/// is refused, never quietly skipped.
#[cfg(not(feature = "enhance"))]
mod without_onnx {
    use super::{Built, Cancel, PixlError};
    use crate::ai::{OnnxModel, absent};

    pub(crate) fn load_runtime(_path: &str, field: &str) -> Result<(), PixlError> {
        Err(absent(field))
    }

    pub(crate) fn build_session(
        _model: &OnnxModel,
        field: &str,
        _cancel: (Cancel, &str),
    ) -> Result<Built, PixlError> {
        Err(absent(field))
    }

    pub(crate) fn runtime_version() -> Option<String> {
        None
    }
}

pub(crate) fn stage(stage: &str, detail: impl std::fmt::Display) -> PixlError {
    PixlError::Model {
        stage: stage.to_string(),
        detail: detail.to_string(),
    }
}

/// A model ready to run.
pub(crate) struct LoadedModel {
    description: ModelDescription,
    /// What a report says ran.
    ran: ModelRan,
    runner: Runner,
}

/// Raises a scoped helper thread's stop flag when dropped: `thread::scope`
/// joins the helper even while a panic unwinds out of the work beside it, so
/// a flag raised only on the normal path would leave the call hanging.
pub(crate) struct StopOnDrop<'a>(pub(crate) &'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}

/// Who runs it.
enum Runner {
    #[cfg(feature = "enhance")]
    Onnx(super::onnx::OwnedSession),
    Client(Arc<dyn ModelRuntime>),
}

impl LoadedModel {
    #[cfg(feature = "enhance")]
    pub(crate) fn onnx(
        session: super::onnx::OwnedSession,
        description: ModelDescription,
        ran: ModelRan,
    ) -> Self {
        LoadedModel {
            description,
            ran,
            runner: Runner::Onnx(session),
        }
    }

    /// A client's runtime, its description read once and checked.
    pub(crate) fn client(
        runtime: Arc<dyn ModelRuntime>,
        id: &str,
        version: &str,
    ) -> Result<Self, PixlError> {
        let description = runtime.describe().clone();
        description.validate()?;
        Ok(LoadedModel {
            description,
            ran: ModelRan::Client {
                id: id.to_string(),
                version: version.to_string(),
            },
            runner: Runner::Client(runtime),
        })
    }

    pub(crate) fn inputs(&self) -> &[TensorInfo] {
        &self.description.inputs
    }

    pub(crate) fn outputs(&self) -> &[TensorInfo] {
        &self.description.outputs
    }

    /// What the model states under `key` in its metadata, if anything.
    pub(crate) fn statement(&self, key: &str) -> Option<&str> {
        self.description
            .metadata
            .get(key)
            .map(String::as_str)
            .filter(|s| !s.is_empty())
    }

    pub(crate) fn ran(&self) -> &ModelRan {
        &self.ran
    }
}

/// A session as [`build_session`] made it.
pub(crate) struct Built {
    pub session: LoadedModel,
    /// Loading, provider compilation (and the CoreML cache's hash) included.
    pub load_ms: u64,
    /// How a CoreML load used its cache, when it had one.
    pub coreml_cache: Option<CoreMlCacheUse>,
}

/// Run `model` on `inputs` and hand back the outputs named in `wanted`, in
/// that order: the one place a token reaches inside a model (item 59).
///
/// The token is checked first and once the run returns (`Cancelled { stage:
/// at }`). While it runs, ONNX Runtime is stopped through its terminate flag
/// (`onnx::run`), and a client's runtime looks at the token itself. A
/// client's answer is checked against what its model declares before a
/// sample of it is used (`port`).
pub(crate) fn run_until_cancelled(
    model: &mut LoadedModel,
    inputs: Vec<Tensor<'_>>,
    wanted: &[&str],
    cancel: Cancel<'_>,
    at: &str,
) -> Result<Vec<Tensor<'static>>, PixlError> {
    cancel.check(at)?;
    #[cfg_attr(
        not(feature = "enhance"),
        allow(clippy::infallible_destructuring_match)
    )]
    let runtime = match &mut model.runner {
        #[cfg(feature = "enhance")]
        Runner::Onnx(session) => {
            return super::onnx::run(session, &inputs, wanted, cancel, at);
        }
        Runner::Client(runtime) => runtime,
    };
    let token = cancel.token().unwrap_or_else(CancelToken::new);
    let answered = runtime.run(inputs, &token);
    cancel.check(at)?;
    let refused = |why: String| stage("run", format!("{}: {why}", model.ran));
    let mut answered = answered.map_err(|e| refused(e.to_string()))?;
    model.description.check_answer(&answered).map_err(refused)?;
    wanted
        .iter()
        .enumerate()
        .map(|(k, name)| {
            let i = answered
                .iter()
                .position(|t| t.name == *name)
                .ok_or_else(|| stage("run", format!("the model produced no `{name}` output")))?;
            // Two readers of one output each get it.
            Ok(if wanted[k + 1..].contains(name) {
                answered[i].clone()
            } else {
                answered.swap_remove(i)
            })
        })
        .collect()
}

/// The key a graph states its model space under, in its custom metadata
/// (`metadata_props`): the request's own JSON for `model_space`, written by
/// PIXL's exporter (Pass 137).
pub(crate) const SPACE_KEY: &str = "pixl.model_space";

/// The pin (Pass 137): a graph that states its model space runs in no
/// other, and a `ModelSpace::PixlRgb` request needs a graph that states it
/// (a model run through another curve still answers a picture, so nothing
/// else would catch it). A graph that states nothing is taken at the
/// request's word for sRGB, as every graph was before.
/// `field` is the request's `model_space`.
pub(crate) fn check_pinned_space(
    session: &LoadedModel,
    stated: &ModelSpace,
    field: &str,
) -> Result<(), PixlError> {
    match session.statement(SPACE_KEY) {
        None => match stated {
            ModelSpace::Srgb => Ok(()),
            ModelSpace::PixlRgb { .. } => Err(PixlError::invalid(
                field,
                format!(
                    "the graph states no model space (`{SPACE_KEY}` in its metadata), and ModelSpace::PixlRgb needs one that states {}: only a graph exported for this curve reads it — state the space the model was trained in",
                    stated.json()
                ),
            )),
        },
        Some(text) => match ModelSpace::from_json(text) {
            Some(graph) if graph == *stated => Ok(()),
            _ => Err(PixlError::invalid(
                field,
                format!(
                    "the graph states `{text}` (`{SPACE_KEY}` in its metadata) and the request {}: a model reads the space it was trained in — state the graph's",
                    stated.json()
                ),
            )),
        },
    }
}

/// [`run_until_cancelled`] for one float output: its shape and samples.
pub(crate) fn read_one(
    model: &mut LoadedModel,
    inputs: Vec<Tensor<'_>>,
    output: &str,
    (cancel, at): (Cancel<'_>, &str),
) -> Result<(Vec<i64>, Vec<f32>), PixlError> {
    run_until_cancelled(model, inputs, &[output], cancel, at)?
        .swap_remove(0)
        .into_floats()
}

pub(crate) fn element_of(e: TensorElement) -> ElementType {
    match e {
        TensorElement::F32 => ElementType::F32,
        TensorElement::F16 => ElementType::F16,
    }
}

pub(crate) fn names(tensors: &[TensorInfo]) -> String {
    tensors
        .iter()
        .map(|t| format!("`{}`", t.name))
        .collect::<Vec<_>>()
        .join(", ")
}

/// Conditioning resolved to numbers for one image: constant planes after the
/// colour channels, and named tensors.
#[derive(Debug, Clone, Default)]
pub(crate) struct Extras {
    pub channels: Vec<f32>,
    pub tensors: Vec<(String, f32)>,
}

/// A named conditioning tensor, as the model declares it.
struct ExtraTensor {
    name: String,
    shape: Vec<usize>,
    element: TensorElement,
    value: f32,
}

/// One image model, ×`scale`, checked against its description and ready to
/// run tiles — on a session built for it, or on a caller's, held until the
/// model is dropped.
pub(crate) struct ImageModel<'a> {
    session: Held<'a>,
    input: TensorSpec,
    output: TensorSpec,
    scale: u32,
    /// The request's field that an answer of another size is refused by.
    scale_field: String,
    planes: Vec<f32>,
    tensors: Vec<ExtraTensor>,
    /// The model space's range, which the answer is clamped into.
    range: (f32, f32),
    /// Output samples clamped into that range, over every tile so far.
    clamped: u64,
    /// Of the output's values, those that were not numbers (Pass 98 E1).
    non_finite: u64,
    /// The request's token: each tile runs through [`run_until_cancelled`],
    /// so a cancel stops a running tile, `Cancelled { stage: at }`.
    cancel: Cancel<'a>,
    at: &'static str,
}

impl<'a> ImageModel<'a> {
    /// Build the session (or take the caller's from `sessions`) and check the
    /// graph: the named image input, a
    /// rank-4 tensor of 3 colour channels plus one per conditioning plane in
    /// the declared layout and element type, with spatial dimensions the
    /// `tiling` can feed; every other input named by a conditioning tensor
    /// (and nothing named that the model lacks); and the named output
    /// (others are ignored) of the declared element type. `space` is the
    /// model space the request states: the graph is held to it
    /// ([`check_pinned_space`]), and its range is what the answer is
    /// clamped into. `field` names the request's model for every refusal but
    /// an answer's size, which is `scale_field`'s.
    /// `cancel` stops a running tile (`Cancelled { stage: at }`).
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn load(
        model: &ModelRef,
        space: &ModelSpace,
        input: &TensorSpec,
        output: &TensorSpec,
        tiling: &ModelInput,
        scale: u32,
        extras: &Extras,
        field: &str,
        scale_field: &str,
        sessions: Sessions<'a>,
        (cancel, at): (Cancel<'a>, &'static str),
    ) -> Result<(Self, Loaded), PixlError> {
        let (session, loaded) = acquire(model, sessions, &format!("{field}.model"), (cancel, at))?;
        check_pinned_space(&session, space, &format!("{field}.model_space"))?;
        let inputs = session.inputs();
        let Some(tin) = inputs.iter().find(|i| i.name == input.name) else {
            return Err(PixlError::invalid(
                &format!("{field}.input.name"),
                format!(
                    "the model has no input `{}`; its inputs are {}",
                    input.name,
                    names(inputs)
                ),
            ));
        };
        let unnamed: Vec<String> = inputs
            .iter()
            .map(|i| &i.name)
            .filter(|n| **n != input.name && !extras.tensors.iter().any(|(t, _)| t == *n))
            .map(|n| format!("`{n}`"))
            .collect();
        if !unnamed.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.conditioning"),
                format!(
                    "the model also takes {}, which no conditioning names; its inputs are {}",
                    unnamed.join(", "),
                    names(inputs)
                ),
            ));
        }
        let mut tensors = Vec::with_capacity(extras.tensors.len());
        for (name, value) in &extras.tensors {
            let Some(t) = inputs.iter().find(|i| i.name == *name) else {
                return Err(PixlError::invalid(
                    &format!("{field}.conditioning"),
                    format!(
                        "the model has no input `{name}`; its inputs are {}",
                        names(inputs)
                    ),
                ));
            };
            let element = match &t.element {
                ElementType::F32 => TensorElement::F32,
                ElementType::F16 => TensorElement::F16,
                other @ (ElementType::I64
                | ElementType::I32
                | ElementType::U8
                | ElementType::Bool
                | ElementType::Other(_)) => {
                    return Err(stage(
                        "inspect-model",
                        format!(
                            "the conditioning input `{name}` is {other:?}; PIXL fills f32 and f16 tensors"
                        ),
                    ));
                }
            };
            // A free dimension is 1, and so is one stated as 0.
            let shape = t.shape.iter().map(|d| d.unwrap_or(1).max(1)).collect();
            tensors.push(ExtraTensor {
                name: name.clone(),
                shape,
                element,
                value: *value,
            });
        }
        let declared = &tin.element;
        if *declared != element_of(input.element) {
            return Err(PixlError::invalid(
                &format!("{field}.input.element"),
                format!(
                    "`{}` is {declared:?} in the model, not {:?}",
                    input.name, input.element
                ),
            ));
        }
        let dims = tin.dims();
        let (c, hw) = match input.layout {
            TensorLayout::Nchw => (1, (2, 3)),
            TensorLayout::Nhwc => (3, (1, 2)),
        };
        if dims.len() != 4 || !matches!(dims[0], 1 | -1) {
            return Err(stage(
                "inspect-model",
                format!(
                    "`{}` is shaped {dims:?}; an image model takes a batch of one, rank 4",
                    input.name
                ),
            ));
        }
        // The declared channel axis must hold the colour channels and the
        // conditioning planes (or be dynamic); an axis where the other
        // layout has that count is the other layout.
        let want = 3 + extras.channels.len() as i64;
        let other = if c == 1 { 3 } else { 1 };
        if dims[c] != want && (dims[c] != -1 || dims[other] == want) {
            let (which, why) = if dims[other] == want {
                (
                    "input.layout",
                    format!(
                        "its {want} channels are where {:?} does not put them",
                        input.layout
                    ),
                )
            } else {
                (
                    "conditioning",
                    format!(
                        "it has {} channels, and PIXL feeds 3 colour channels and {} conditioning plane(s)",
                        dims[c],
                        extras.channels.len()
                    ),
                )
            };
            return Err(PixlError::invalid(
                &format!("{field}.{which}"),
                format!("`{}` is shaped {dims:?}: {why}", input.name),
            ));
        }
        let (mh, mw) = (dims[hw.0], dims[hw.1]);
        match (*tiling, mh, mw) {
            (_, -1, -1) => {}
            (ModelInput::Fixed { width, height, .. }, h, w)
                if h == height as i64 && w == width as i64 => {}
            (ModelInput::Fixed { width, height, .. }, h, w) => {
                return Err(PixlError::invalid(
                    &format!("{field}.tiling"),
                    format!(
                        "the model takes {w}×{h}, not the {width}×{height} ModelInput::Fixed states"
                    ),
                ));
            }
            (ModelInput::Dynamic { .. }, h, w) if h > 0 && w > 0 => {
                return Err(PixlError::invalid(
                    &format!("{field}.tiling"),
                    format!(
                        "the model's input is fixed at {w}×{h}; describe it with ModelInput::Fixed {{ width: {w}, height: {h}, .. }}"
                    ),
                ));
            }
            (_, h, w) => {
                return Err(stage(
                    "inspect-model",
                    format!(
                        "`{}` has spatial dimensions {h}×{w}, neither fixed nor dynamic in both",
                        input.name
                    ),
                ));
            }
        }
        let outputs = session.outputs();
        let Some(tout) = outputs.iter().find(|o| o.name == output.name) else {
            return Err(PixlError::invalid(
                &format!("{field}.output.name"),
                format!(
                    "the model has no output `{}`; its outputs are {}",
                    output.name,
                    names(outputs)
                ),
            ));
        };
        let declared = &tout.element;
        if *declared != element_of(output.element) {
            return Err(PixlError::invalid(
                &format!("{field}.output.element"),
                format!(
                    "`{}` is {declared:?} in the model, not {:?}",
                    output.name, output.element
                ),
            ));
        }
        Ok((
            ImageModel {
                session,
                input: input.clone(),
                output: output.clone(),
                scale,
                scale_field: scale_field.to_string(),
                planes: extras.channels.clone(),
                tensors,
                range: space.range(),
                clamped: 0,
                non_finite: 0,
                cancel,
                at,
            },
            loaded,
        ))
    }

    /// Output samples clamped into the model space's range so far.
    pub(crate) fn clamped(&self) -> u64 {
        self.clamped
    }

    /// Output values that were NaN or infinite so far (each became 0 or a
    /// bound, and is counted in [`clamped`](Self::clamped) too).
    pub(crate) fn non_finite(&self) -> u64 {
        self.non_finite
    }
}

impl TileModel for ImageModel<'_> {
    fn scale(&self) -> u32 {
        self.scale
    }

    fn run(&mut self, rgb: &[f32], width: u32, height: u32) -> Result<Vec<f32>, PixlError> {
        let (w, h) = (width as usize, height as usize);
        let packed = pack(rgb, w, h, &self.input, &self.planes);
        let ch = 3 + self.planes.len();
        let shape = match self.input.layout {
            TensorLayout::Nchw => vec![1usize, ch, h, w],
            TensorLayout::Nhwc => vec![1usize, h, w, ch],
        };
        let mut feed = vec![Tensor::floats(
            &self.input.name,
            shape,
            packed,
            self.input.element,
        )];
        for t in &self.tensors {
            let len = t.shape.iter().product();
            feed.push(Tensor::floats(
                &t.name,
                t.shape.clone(),
                vec![t.value; len],
                t.element,
            ));
        }
        let (dims, data) = read_one(
            &mut self.session,
            feed,
            &self.output.name,
            (self.cancel, self.at),
        )?;
        let (c, hw) = match self.output.layout {
            TensorLayout::Nchw => (1, (2, 3)),
            TensorLayout::Nhwc => (3, (1, 2)),
        };
        if dims.len() != 4 || dims[0] != 1 || dims[c] != 3 {
            return Err(stage(
                "run",
                format!(
                    "the model's output `{}` is shaped {dims:?}; expected a batch of one 3-channel image laid out {:?}",
                    self.output.name, self.output.layout
                ),
            ));
        }
        let (oh, ow) = (dims[hw.0] as usize, dims[hw.1] as usize);
        // The count alone takes a transposed answer for a picture.
        let s = self.scale as usize;
        if (oh, ow) != (h * s, w * s) {
            return Err(PixlError::invalid(
                &self.scale_field,
                format!(
                    "the model turned a {w}x{h} tile into an output shaped {dims:?}, not the declared ×{s}"
                ),
            ));
        }
        if data.len() != oh * ow * 3 {
            return Err(stage(
                "run",
                "the output tensor is shorter than its shape claims",
            ));
        }
        let (rgb, clamped) = unpack(&data, ow, oh, &self.output, self.range);
        self.clamped += clamped;
        self.non_finite += data.iter().filter(|v| !v.is_finite()).count() as u64;
        Ok(rgb)
    }
}

/// A model over `channels` planes laid out `[1, channels, H, W]` in `f32`,
/// fed and answered as they are (no colour order, mean or scale): a RAW
/// denoiser's packed Bayer planes, a learned demosaic's colour planes. It
/// answers `out_channels` planes the same size. Each tile runs through
/// [`run_until_cancelled`], so a token stops a running tile.
pub(crate) struct PlanesModel<'a> {
    session: Held<'a>,
    input: String,
    output: String,
    channels: usize,
    out_channels: usize,
    cancel: Cancel<'a>,
}

/// A planes model whose graph is checked but for how many planes its input
/// declares ([`PlanesModel::open`]): the caller reads that and what the
/// graph states, then settles what is fed ([`feed`](Self::feed)).
pub(crate) struct OpenedPlanes<'a> {
    session: Held<'a>,
    input: String,
    output: String,
    /// The input's shape as the graph declares it (`-1`: a dynamic axis).
    declared: Vec<i64>,
    cancel: Cancel<'a>,
}

impl<'a> OpenedPlanes<'a> {
    /// The planes the graph's input declares; `None` for a dynamic axis.
    pub(crate) fn declared_planes(&self) -> Option<usize> {
        usize::try_from(self.declared[1]).ok()
    }

    /// The input's shape as the graph declares it, for a refusal's words.
    pub(crate) fn declared(&self) -> &[i64] {
        &self.declared
    }

    /// What the graph states under `key` in its metadata
    /// ([`LoadedModel::statement`]).
    pub(crate) fn statement(&self, key: &str) -> Option<&str> {
        self.session.statement(key)
    }

    /// Settle what is fed and answered: `channels` planes in, which the
    /// graph's input must declare (or leave dynamic), and `out_channels`
    /// out. A graph that declares another count is refused by `field`.
    pub(crate) fn feed(
        self,
        channels: usize,
        out_channels: usize,
        field: &str,
    ) -> Result<PlanesModel<'a>, PixlError> {
        if self.declared_planes().is_some_and(|n| n != channels) {
            return Err(PixlError::invalid(
                field,
                format!(
                    "`{}` is shaped {:?}; PIXL feeds [1, {channels}, H, W]",
                    self.input, self.declared
                ),
            ));
        }
        Ok(PlanesModel {
            session: self.session,
            input: self.input,
            output: self.output,
            channels,
            out_channels,
            cancel: self.cancel,
        })
    }
}

impl<'a> PlanesModel<'a> {
    /// Build the session (or take the caller's) and check the graph: the
    /// named input alone, rank 4, `channels` planes (or a dynamic axis),
    /// `f32`, with spatial dimensions `tiling` can feed; the named output,
    /// `f32`, answering as many planes. `field` names the request's model
    /// for every refusal.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn load(
        model: &ModelRef,
        input: &str,
        output: &str,
        tiling: &ModelInput,
        channels: usize,
        field: &str,
        sessions: Sessions<'a>,
        cancel: Cancel<'a>,
    ) -> Result<(Self, Loaded), PixlError> {
        let (opened, loaded) = Self::open(model, input, output, tiling, field, sessions, cancel)?;
        let model = opened.feed(channels, channels, &format!("{field}.input"))?;
        Ok((model, loaded))
    }

    /// [`load`](Self::load) before the planes are counted: everything it
    /// checks but how many planes the input declares.
    pub(crate) fn open(
        model: &ModelRef,
        input: &str,
        output: &str,
        tiling: &ModelInput,
        field: &str,
        sessions: Sessions<'a>,
        cancel: Cancel<'a>,
    ) -> Result<(OpenedPlanes<'a>, Loaded), PixlError> {
        let (session, loaded) = acquire(
            model,
            sessions,
            &format!("{field}.model"),
            (cancel, "decode"),
        )?;
        let inputs = session.inputs();
        let Some(tin) = inputs.iter().find(|i| i.name == input) else {
            return Err(PixlError::invalid(
                &format!("{field}.input"),
                format!(
                    "the model has no input `{input}`; its inputs are {}",
                    names(inputs)
                ),
            ));
        };
        if inputs.len() != 1 {
            return Err(PixlError::invalid(
                &format!("{field}.input"),
                format!(
                    "the model takes {}, and a planes model (a RAW denoiser, a learned demosaic) is fed its planes alone",
                    names(inputs)
                ),
            ));
        }
        if tin.element != ElementType::F32 {
            return Err(PixlError::invalid(
                &format!("{field}.input"),
                format!("`{input}` is {:?}, not f32", tin.element),
            ));
        }
        let dims = tin.dims();
        if dims.len() != 4 || !matches!(dims[0], 1 | -1) {
            return Err(PixlError::invalid(
                &format!("{field}.input"),
                format!("`{input}` is shaped {dims:?}; PIXL feeds [1, planes, H, W]"),
            ));
        }
        match (*tiling, dims[2], dims[3]) {
            (_, -1, -1) => {}
            (ModelInput::Fixed { width, height, .. }, h, w)
                if h == height as i64 && w == width as i64 => {}
            (_, h, w) => {
                return Err(PixlError::invalid(
                    &format!("{field}.tiling"),
                    format!("the model's planes are {w}×{h}, which {tiling:?} does not feed"),
                ));
            }
        }
        let outputs = session.outputs();
        let Some(tout) = outputs.iter().find(|o| o.name == output) else {
            return Err(PixlError::invalid(
                &format!("{field}.output"),
                format!(
                    "the model has no output `{output}`; its outputs are {}",
                    names(outputs)
                ),
            ));
        };
        if tout.element != ElementType::F32 {
            return Err(PixlError::invalid(
                &format!("{field}.output"),
                format!("`{output}` is {:?}, not f32", tout.element),
            ));
        }
        Ok((
            OpenedPlanes {
                session,
                input: input.to_string(),
                output: output.to_string(),
                declared: dims,
                cancel,
            },
            loaded,
        ))
    }
}

impl TileModel for PlanesModel<'_> {
    fn scale(&self) -> u32 {
        1
    }

    fn channels(&self) -> usize {
        self.channels
    }

    fn out_channels(&self) -> usize {
        self.out_channels
    }

    fn run(&mut self, samples: &[f32], width: u32, height: u32) -> Result<Vec<f32>, PixlError> {
        let (w, h, c) = (width as usize, height as usize, self.channels);
        let oc = self.out_channels;
        let mut planar = vec![0f32; w * h * c];
        for (i, px) in samples.chunks_exact(c).enumerate() {
            for (k, &v) in px.iter().enumerate() {
                planar[k * w * h + i] = v;
            }
        }
        let feed = vec![Tensor::floats(
            &self.input,
            vec![1, c, h, w],
            planar,
            TensorElement::F32,
        )];
        let name = &self.output;
        let (dims, data) = read_one(&mut self.session, feed, name, (self.cancel, "decode"))?;
        if dims != [1, oc as i64, h as i64, w as i64] {
            return Err(stage(
                "run",
                format!("the model's output `{name}` is shaped {dims:?}, not [1, {oc}, {h}, {w}]"),
            ));
        }
        let mut out = vec![0f32; w * h * oc];
        for (i, px) in out.chunks_exact_mut(oc).enumerate() {
            for (k, v) in px.iter_mut().enumerate() {
                *v = data[k * w * h + i];
            }
        }
        Ok(out)
    }
}
