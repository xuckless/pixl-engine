//! Port A: a client's own runtime behind every model feature.
//!
//! PIXL ships no model and picks none. A feature a model can drive (upscale,
//! restore, RAW denoise, demosaic, segment, prompt, concept, inpaint, faces)
//! does everything round the model itself: the colour space and curve, the
//! tiles and their seams, padding, conditioning, masks, regions and reports.
//! What is left is "run these named tensors, give back those", and that is
//! [`ModelRuntime`]: Core ML, LiteRT, WebNN, CUDA, a server, or arithmetic.
//!
//! A client implements the trait, wraps it with
//! [`ModelSession::client`](crate::ModelSession::client) under an id and a
//! version it states, names it in a request as
//! [`ModelRef::Client`](crate::ModelRef::Client), and hands the session over
//! beside the request (`sessions`, `Resources::model_sessions`). ONNX Runtime
//! (feature `enhance`) sits behind the same seam (`runtime::LoadedModel`).
//!
//! **An answer is untrusted.** It must hold every output the description
//! declares, once, of the declared element and a shape that fits, as many
//! samples as the shape says, and every sample a number; anything else is
//! `PixlError::Model { stage: "run" }` naming the model and the tensor.

use std::borrow::Cow;
use std::collections::BTreeMap;

use half::f16;

use super::TensorElement;
use crate::cancel::CancelToken;
use crate::error::PixlError;

/// What a tensor's elements are.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ElementType {
    /// 32-bit float.
    F32,
    /// IEEE half precision.
    F16,
    /// 64-bit signed integer.
    I64,
    /// 32-bit signed integer.
    I32,
    /// 8-bit unsigned integer.
    U8,
    /// Boolean.
    Bool,
    /// An element PIXL neither feeds nor reads, by the runtime's name for
    /// it: an ONNX graph may hold one PIXL never touches. Refused in a
    /// client's description.
    Other(String),
}

/// A tensor's elements, row-major (the last dimension runs fastest).
/// Borrowed where PIXL feeds samples it keeps (an embedding's), so a feed
/// copies nothing; a runtime makes its own with `values.into()`.
#[derive(Debug, Clone, PartialEq)]
pub enum TensorData<'a> {
    /// 32-bit floats.
    F32(Cow<'a, [f32]>),
    /// Half floats.
    F16(Cow<'a, [f16]>),
    /// 64-bit signed integers.
    I64(Cow<'a, [i64]>),
    /// 32-bit signed integers.
    I32(Cow<'a, [i32]>),
    /// 8-bit unsigned integers.
    U8(Cow<'a, [u8]>),
    /// Booleans.
    Bool(Cow<'a, [bool]>),
}

impl TensorData<'_> {
    /// What the elements are.
    pub fn element(&self) -> ElementType {
        match self {
            TensorData::F32(_) => ElementType::F32,
            TensorData::F16(_) => ElementType::F16,
            TensorData::I64(_) => ElementType::I64,
            TensorData::I32(_) => ElementType::I32,
            TensorData::U8(_) => ElementType::U8,
            TensorData::Bool(_) => ElementType::Bool,
        }
    }

    /// How many elements it holds.
    pub fn len(&self) -> usize {
        match self {
            TensorData::F32(d) => d.len(),
            TensorData::F16(d) => d.len(),
            TensorData::I64(d) => d.len(),
            TensorData::I32(d) => d.len(),
            TensorData::U8(d) => d.len(),
            TensorData::Bool(d) => d.len(),
        }
    }

    /// Whether it holds none.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The first element that is not a number, if any.
    pub(crate) fn non_finite(&self) -> Option<usize> {
        match self {
            TensorData::F32(d) => d.iter().position(|v| !v.is_finite()),
            TensorData::F16(d) => d.iter().position(|v| !v.is_finite()),
            TensorData::I64(_) | TensorData::I32(_) | TensorData::U8(_) | TensorData::Bool(_) => {
                None
            }
        }
    }

    /// The same elements, borrowed from this.
    fn view(&self) -> TensorData<'_> {
        match self {
            TensorData::F32(d) => TensorData::F32(Cow::Borrowed(d)),
            TensorData::F16(d) => TensorData::F16(Cow::Borrowed(d)),
            TensorData::I64(d) => TensorData::I64(Cow::Borrowed(d)),
            TensorData::I32(d) => TensorData::I32(Cow::Borrowed(d)),
            TensorData::U8(d) => TensorData::U8(Cow::Borrowed(d)),
            TensorData::Bool(d) => TensorData::Bool(Cow::Borrowed(d)),
        }
    }
}

/// One named tensor, as a runtime is fed it and answers it.
#[derive(Debug, Clone, PartialEq)]
pub struct Tensor<'a> {
    /// The name the model's description gives it.
    pub name: String,
    /// Every dimension, outermost first; their product is `data`'s length.
    pub shape: Vec<usize>,
    /// The elements, row-major.
    pub data: TensorData<'a>,
}

impl Tensor<'static> {
    /// Float samples as the element a request states.
    pub(crate) fn floats(
        name: &str,
        shape: Vec<usize>,
        data: Vec<f32>,
        element: TensorElement,
    ) -> Self {
        Tensor {
            name: name.to_string(),
            shape,
            data: match element {
                TensorElement::F32 => TensorData::F32(data.into()),
                TensorElement::F16 => {
                    TensorData::F16(data.into_iter().map(f16::from_f32).collect())
                }
            },
        }
    }
}

impl Tensor<'_> {
    /// The same tensor, its elements borrowed: to feed one many times.
    pub(crate) fn view(&self) -> Tensor<'_> {
        Tensor {
            name: self.name.clone(),
            shape: self.shape.clone(),
            data: self.data.view(),
        }
    }

    /// Its shape and its elements as `f32`, whichever of `f32` and `f16`
    /// they are.
    pub(crate) fn into_floats(self) -> Result<(Vec<i64>, Vec<f32>), PixlError> {
        let values = match self.data {
            TensorData::F32(d) => d.into_owned(),
            TensorData::F16(d) => d.iter().map(|v| v.to_f32()).collect(),
            other @ (TensorData::I64(_)
            | TensorData::I32(_)
            | TensorData::U8(_)
            | TensorData::Bool(_)) => {
                return Err(super::runtime::stage(
                    "run",
                    format!(
                        "`{}` is {:?}, neither f32 nor f16; PIXL reads samples from those",
                        self.name,
                        other.element()
                    ),
                ));
            }
        };
        Ok((self.shape.iter().map(|&d| d as i64).collect(), values))
    }
}

/// One input or output, as a model declares it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// The tensor's name, by which it is fed and read.
    pub name: String,
    /// What its elements are.
    pub element: ElementType,
    /// Every dimension, outermost first; `None` is free (any size).
    pub shape: Vec<Option<usize>>,
}

impl TensorInfo {
    /// The shape with a free dimension as `-1`, as a refusal prints it.
    pub(crate) fn dims(&self) -> Vec<i64> {
        self.shape
            .iter()
            .map(|d| d.map_or(-1, |d| d as i64))
            .collect()
    }

    /// Whether `shape` is one this declares.
    fn fits(&self, shape: &[usize]) -> bool {
        self.shape.len() == shape.len()
            && self
                .shape
                .iter()
                .zip(shape)
                .all(|(declared, &d)| declared.is_none_or(|n| n == d))
    }
}

/// What a model says of itself: its tensors, and what it states about how it
/// was made.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelDescription {
    /// Every input it must be fed.
    pub inputs: Vec<TensorInfo>,
    /// Every output it answers, all of them on every run.
    pub outputs: Vec<TensorInfo>,
    /// What it states under a key. PIXL reads `pixl.model_space` (the
    /// request's JSON for `model_space`; required under
    /// `ModelSpace::PixlRgb`), and a learned demosaic's
    /// `pixl.mosaic_encoding` and `pixl.mosaic_noise`; a request that states
    /// another is refused by that field. An empty value states nothing.
    pub metadata: BTreeMap<String, String>,
}

impl ModelDescription {
    /// Refused by `runtime.inputs[i]` and `runtime.outputs[i]`: a tensor
    /// with no name, a name used twice, an element PIXL does not carry, or
    /// no output at all.
    pub(crate) fn validate(&self) -> Result<(), PixlError> {
        if self.outputs.is_empty() {
            return Err(PixlError::invalid(
                "runtime.outputs",
                "a model answers at least one tensor",
            ));
        }
        for (side, tensors) in [("inputs", &self.inputs), ("outputs", &self.outputs)] {
            for (i, t) in tensors.iter().enumerate() {
                let at = format!("runtime.{side}[{i}]");
                if t.name.is_empty() || tensors[..i].iter().any(|o| o.name == t.name) {
                    return Err(PixlError::invalid(
                        &format!("{at}.name"),
                        format!("`{}` must be a non-empty name, used once", t.name),
                    ));
                }
                if let ElementType::Other(what) = &t.element {
                    return Err(PixlError::invalid(
                        &format!("{at}.element"),
                        format!("`{}` is {what}, which no feature feeds or reads", t.name),
                    ));
                }
            }
        }
        Ok(())
    }

    /// That `answered` is what this declares (the module's rule), or which
    /// tensor is not and why.
    pub(crate) fn check_answer(&self, answered: &[Tensor]) -> Result<(), String> {
        for (i, t) in answered.iter().enumerate() {
            let name = &t.name;
            let Some(declared) = self.outputs.iter().find(|o| o.name == *name) else {
                return Err(format!(
                    "answered `{name}`, which it does not declare; its outputs are {}",
                    super::runtime::names(&self.outputs)
                ));
            };
            if answered[..i].iter().any(|o| o.name == *name) {
                return Err(format!("answered `{name}` twice"));
            }
            if t.data.element() != declared.element {
                return Err(format!(
                    "answered `{name}` as {:?}; it declares {:?}",
                    t.data.element(),
                    declared.element
                ));
            }
            if !declared.fits(&t.shape) {
                return Err(format!(
                    "answered `{name}` shaped {:?}; it declares {:?}",
                    t.shape,
                    declared.dims()
                ));
            }
            let holds = t.shape.iter().try_fold(1usize, |n, &d| n.checked_mul(d));
            if holds != Some(t.data.len()) {
                return Err(format!(
                    "answered `{name}` shaped {:?} with {} elements",
                    t.shape,
                    t.data.len()
                ));
            }
            if let Some(at) = t.data.non_finite() {
                return Err(format!(
                    "answered `{name}` with an element that is not a number, at index {at}"
                ));
            }
        }
        match self
            .outputs
            .iter()
            .find(|o| !answered.iter().any(|t| t.name == o.name))
        {
            Some(o) => Err(format!("answered no `{}`, which it declares", o.name)),
            None => Ok(()),
        }
    }
}

/// A client's own way of running one model: Port A.
///
/// PIXL calls [`run`](Self::run) from the thread that called it, one call at
/// a time for each `ModelSession`, and holds no thread of its own for it. A
/// runtime that panics poisons its session, as any model does; a later call
/// on it is refused by `sessions[i]`.
pub trait ModelRuntime: Send + Sync {
    /// The model's tensors by name, element and shape, and its metadata.
    /// Read once, when the session is made: a model does not change under
    /// its id and version.
    fn describe(&self) -> &ModelDescription;

    /// Run the model once. `inputs` holds every declared input the feature
    /// feeds, once, in no stated order; the answer holds every declared
    /// output, in any order, as numbers.
    ///
    /// `cancel` is the call's token (one never set when the call has none):
    /// look at [`CancelToken::is_cancelled`] between steps and return any
    /// error to stop; the call is then `PixlError::Cancelled`, whatever the
    /// error was. Any other error is reported as `PixlError::Model { stage:
    /// "run" }` with its text and the model's id. The same inputs must give
    /// the same answer: PIXL's own work is the same at any thread count, and
    /// a region is the full render cut only if the model is as steady.
    fn run(
        &self,
        inputs: Vec<Tensor<'_>>,
        cancel: &CancelToken,
    ) -> Result<Vec<Tensor<'static>>, PixlError>;
}
