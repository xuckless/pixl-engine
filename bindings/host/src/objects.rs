//! The things that cross beside the JSON.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, TryLockError};

use pixl_engine::graph::live::LiveStroke;
use pixl_engine::graph::nodes::pixel_source::CallerPixels;
use pixl_engine::graph::value::MeshGeometry;
use pixl_engine::graph::{AudioValue, FrameProvider, Graph, RenderCache, Value};
use pixl_engine::pixl_audio::Program;
use pixl_engine::{
    CancelToken, FontData, GpuFrame, GpuSession, GpuTexture, Image, ModelSession, PixlError, Pool,
    PromptEmbedding,
};

/// Something one call uses at a time and may use up. A second call that wants
/// it meanwhile is refused, never made to wait.
pub struct Taken<T>(Mutex<Option<T>>);

impl<T> Taken<T> {
    pub fn new(value: T) -> Arc<Taken<T>> {
        Arc::new(Taken(Mutex::new(Some(value))))
    }

    /// Run `f` on what is held. Refused by `field` when another call has it.
    pub fn with<R>(
        &self,
        field: &str,
        f: impl FnOnce(&mut Option<T>) -> Result<R, PixlError>,
    ) -> Result<R, PixlError> {
        let mut held = match self.0.try_lock() {
            Ok(held) => held,
            Err(TryLockError::Poisoned(p)) => p.into_inner(),
            Err(TryLockError::WouldBlock) => {
                return Err(PixlError::invalid_public(
                    field,
                    "another call is using it; make this one when that one has answered",
                ));
            }
        };
        f(&mut held)
    }

    /// Take it out for good. Refused by `field` when it is gone or in use.
    pub fn take(&self, field: &str) -> Result<T, PixlError> {
        self.with(field, |held| held.take().ok_or_else(|| gone(field)))
    }
}

pub(crate) fn gone(field: &str) -> PixlError {
    PixlError::invalid_public(field, "it was already used up")
}

macro_rules! objects {
    ($($(#[$doc:meta])* $kind:ident($type:ty) = $name:literal,)+) => {
        /// One thing that is not JSON.
        #[derive(Clone)]
        pub enum Object {
            $($(#[$doc])* $kind($type),)+
        }

        impl Object {
            /// What it is, as refusals say it.
            pub fn kind(&self) -> &'static str {
                match self {
                    $(Object::$kind(_) => $name,)+
                }
            }
        }

        $(impl Kind for $type {
            const NAME: &'static str = $name;
            fn of(object: &Object) -> Option<Self> {
                if let Object::$kind(o) = object {
                    Some(o.clone())
                } else {
                    None
                }
            }
        })+
    };
}

/// A type an [`Object`] can hold.
pub trait Kind: Sized {
    const NAME: &'static str;
    fn of(object: &Object) -> Option<Self>;
}

objects! {
    /// A file's bytes, or raw samples.
    Bytes(Arc<Vec<u8>>) = "bytes",
    /// Samples: a picture's, a plane's, a sound's.
    Floats(Arc<Vec<f32>>) = "floats",
    Graph(Arc<Graph>) = "a graph",
    /// A picture for a `Still` node.
    Still(Arc<Image>) = "a still",
    /// Samples for a `PixelSource` node.
    Pixels(Arc<CallerPixels>) = "pixels",
    /// Frames for a `FrameSourceRead` node, asked for as they are needed.
    FrameSource(Arc<dyn FrameProvider>) = "a frame source",
    Sound(Arc<AudioValue>) = "a sound",
    Font(Arc<FontData>) = "a font",
    Mesh(Arc<MeshGeometry>) = "a mesh",
    /// A render's output kept as it is: to pin, or to paint on.
    Value(Value) = "a kept output",
    Model(Arc<ModelSession>) = "a model",
    Embedding(Arc<PromptEmbedding>) = "a prompt embedding",
    Gpu(Arc<GpuSession>) = "a GPU session",
    Frame(Arc<GpuFrame>) = "a GPU frame",
    Texture(Arc<GpuTexture>) = "a GPU texture",
    Cache(Arc<RenderCache>) = "a render cache",
    Pool(Arc<Pool>) = "a thread pool",
    Cancel(Arc<CancelToken>) = "a cancel token",
    /// A stroke being drawn.
    Stroke(Arc<Taken<LiveStroke>>) = "a live stroke",
    /// Sound compiled for a player.
    Program(Arc<Taken<Box<Program>>>) = "an audio program",
}

/// Objects by name.
#[derive(Clone)]
pub struct Objects(BTreeMap<String, Object>);

impl Objects {
    #[expect(clippy::new_without_default)]
    pub fn new() -> Objects {
        Objects(BTreeMap::new())
    }

    /// Put `object` under `name`, in the place of what was there.
    pub fn set(&mut self, name: &str, object: Object) {
        self.0.insert(name.to_string(), object);
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.0.keys().map(String::as_str)
    }

    /// The object `name`, or `None`. Refused by the name when it is of
    /// another kind.
    pub(crate) fn given<T: Kind>(&self, name: &str) -> Result<Option<T>, PixlError> {
        self.0.get(name).map(|o| typed(name, o)).transpose()
    }

    /// The object `name`, refused by it when there is none.
    pub(crate) fn needed<T: Kind>(&self, name: &str) -> Result<T, PixlError> {
        self.given(name)?
            .ok_or_else(|| PixlError::invalid_public(name, format!("needs {}", T::NAME)))
    }

    /// Every object under `prefix`, by the rest of its name, in order.
    pub(crate) fn group<T: Kind, C: FromIterator<(String, T)>>(
        &self,
        prefix: &str,
    ) -> Result<C, PixlError> {
        self.0
            .iter()
            .filter_map(|(name, o)| Some((name, name.strip_prefix(prefix)?, o)))
            .map(|(name, key, o)| Ok((key.to_string(), typed(name, o)?)))
            .collect()
    }
}

fn typed<T: Kind>(name: &str, object: &Object) -> Result<T, PixlError> {
    T::of(object).ok_or_else(|| {
        PixlError::invalid_public(name, format!("needs {}, got {}", T::NAME, object.kind()))
    })
}
