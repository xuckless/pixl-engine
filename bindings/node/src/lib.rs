//! Node-API binding for the PIXL engine.
//!
//! One function, [`call`], reaches every call of `pixl-host` by name: a JSON
//! request in the engine's own words, and beside it the things that are not
//! JSON, each a [`PixlObject`] under a name. It runs on the libuv thread pool
//! and answers a [`CallReply`]: a JSON report, and objects under names the
//! next call takes as they are. `lib.js` gives each call a function of its
//! own and turns `Buffer`s and `Float32Array`s into objects and back.
//!
//! Errors reach JavaScript as an `Error` whose message is the JSON document
//! `{ code, message, detail }`; `lib.js` turns that into a `PixlError`.

use std::sync::Arc;

use napi::bindgen_prelude::*;
use napi_derive::napi;
use pixl_engine::PixlError;
use pixl_engine::pixl_audio::{Event, LoopRange, Runtime};
use pixl_host::{CALLS, Object, Objects, error_json};
use serde_json::Value;

/// The version of the engine compiled into this addon — what it will
/// actually run, whatever package it was installed from.
#[napi]
pub fn engine_version() -> String {
    pixl_engine::VERSION.to_string()
}

/// This binding crate's own version. Release tooling keeps it, the engine's
/// and `package.json`'s in lockstep; `lib.js` refuses to load an addon where
/// they disagree.
#[napi]
pub fn binding_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Which build this addon is (E69): the engine and binding versions, the
/// commit it was built from (`PIXL_BUILD_COMMIT` when the build set it, else
/// git's HEAD, else `"unknown"`), whether the tree had changes to tracked
/// files (`null` when that could not be told — always for a stated commit),
/// `"release"` for the release workflow's builds (`PIXL_RELEASE=1`) and
/// `"development"` for every other, and the cargo features compiled in.
/// Two addons stating one version are told apart by `commit`.
#[napi(ts_return_type = "BuildInfo")]
pub fn build_info() -> Value {
    let features: Vec<&str> = [
        ("enhance", cfg!(feature = "enhance")),
        ("gpu", cfg!(feature = "gpu")),
        ("vendored", cfg!(feature = "vendored")),
    ]
    .into_iter()
    .filter_map(|(name, on)| on.then_some(name))
    .collect();
    serde_json::json!({
        "engine": pixl_engine::VERSION,
        "binding": env!("CARGO_PKG_VERSION"),
        "commit": env!("PIXL_BUILD_COMMIT"),
        "dirty": match env!("PIXL_BUILD_DIRTY") {
            "true" => Value::Bool(true),
            "false" => Value::Bool(false),
            _ => Value::Null,
        },
        "kind": env!("PIXL_BUILD_KIND"),
        "features": features,
    })
}

/// The names `call` answers to.
#[napi]
pub fn call_names() -> Vec<String> {
    CALLS.iter().map(|c| c.name.to_string()).collect()
}

fn engine_error(e: PixlError) -> Error {
    Error::new(Status::GenericFailure, error_json(&e).to_string())
}

fn refused(field: &str, detail: &str) -> Error {
    engine_error(PixlError::invalid_public(field, detail))
}

/// One thing that is not JSON: samples, a file, a graph, a font, a loaded
/// model, a GPU session, a cache, a cancel token. A call's reply makes them;
/// `ofBytes` and `ofFloats` make them from JavaScript's own arrays (the data
/// is copied). Its native memory can be large and V8 does not see it, so
/// `close()` one that is done with; a call that is using it keeps it until it
/// ends.
#[napi]
pub struct PixlObject {
    inner: Option<Object>,
}

impl PixlObject {
    fn live(&self) -> Result<&Object> {
        self.inner
            .as_ref()
            .ok_or_else(|| refused("object", "this object was closed"))
    }
}

#[napi]
impl PixlObject {
    /// What it is: `"bytes"`, `"floats"`, `"a graph"` and so on.
    #[napi(getter)]
    pub fn kind(&self) -> Result<String> {
        Ok(self.live()?.kind().to_string())
    }

    /// Whether `close` has been called.
    #[napi(getter)]
    pub fn closed(&self) -> bool {
        self.inner.is_none()
    }

    /// Let it go. A call that names it afterwards is refused.
    #[napi]
    pub fn close(&mut self) {
        self.inner = None;
    }

    /// The bytes of a `"bytes"` object, which is closed by it.
    #[napi]
    pub fn into_bytes(&mut self) -> Result<Buffer> {
        match self.inner.take() {
            Some(Object::Bytes(b)) => Ok(Buffer::from(
                Arc::try_unwrap(b).unwrap_or_else(|shared| (*shared).clone()),
            )),
            other => {
                self.inner = other;
                Err(refused("object", "holds no bytes"))
            }
        }
    }

    /// The samples of a `"floats"` object, which is closed by it.
    #[napi]
    pub fn into_floats(&mut self) -> Result<Float32Array> {
        match self.inner.take() {
            Some(Object::Floats(f)) => Ok(Float32Array::new(
                Arc::try_unwrap(f).unwrap_or_else(|shared| (*shared).clone()),
            )),
            other => {
                self.inner = other;
                Err(refused("object", "holds no floats"))
            }
        }
    }

    /// Ask the calls holding this cancel token to stop. Refused for another
    /// kind of object.
    #[napi]
    pub fn cancel(&self) -> Result<()> {
        match self.live()? {
            Object::Cancel(token) => {
                token.cancel();
                Ok(())
            }
            other => Err(refused(
                "object",
                &format!("is {}, not a cancel token", other.kind()),
            )),
        }
    }

    /// Whether this cancel token has been cancelled. Refused for another kind
    /// of object.
    #[napi(getter)]
    pub fn cancelled(&self) -> Result<bool> {
        match self.live()? {
            Object::Cancel(token) => Ok(token.is_cancelled()),
            other => Err(refused(
                "object",
                &format!("is {}, not a cancel token", other.kind()),
            )),
        }
    }

    /// What the calls holding this cancel token have counted so far: `done` of
    /// the `total` steps laid out (`total` grows as a call reaches each stage
    /// that loops). Read it from a timer.
    #[napi(getter)]
    pub fn progress(&self) -> Result<Progress> {
        match self.live()? {
            Object::Cancel(token) => {
                let p = token.progress();
                Ok(Progress {
                    done: p.done as f64,
                    total: p.total as f64,
                })
            }
            other => Err(refused(
                "object",
                &format!("is {}, not a cancel token", other.kind()),
            )),
        }
    }
}

/// Both are exact below 2^53.
#[napi(object)]
pub struct Progress {
    pub done: f64,
    pub total: f64,
}

/// `bytes` as an object: a file, raw samples.
#[napi]
pub fn object_of_bytes(bytes: Buffer) -> PixlObject {
    PixlObject {
        inner: Some(Object::Bytes(Arc::new(bytes.to_vec()))),
    }
}

/// `floats` as an object: a sound's samples.
#[napi]
pub fn object_of_floats(floats: Float32Array) -> PixlObject {
    PixlObject {
        inner: Some(Object::Floats(Arc::new(floats.to_vec()))),
    }
}

/// What a call made: its report, and its objects by name, each taken once.
#[napi]
pub struct CallReply {
    json: Value,
    objects: Vec<(String, Object)>,
}

#[napi]
impl CallReply {
    #[napi(getter)]
    pub fn report(&self) -> Value {
        self.json.clone()
    }

    /// The names of the objects not yet taken.
    #[napi(getter)]
    pub fn names(&self) -> Vec<String> {
        self.objects.iter().map(|(name, _)| name.clone()).collect()
    }

    /// The object `name`, out of the reply.
    #[napi]
    pub fn take(&mut self, name: String) -> Result<PixlObject> {
        let i = self
            .objects
            .iter()
            .position(|(n, _)| *n == name)
            .ok_or_else(|| refused("name", "the reply holds no such object"))?;
        Ok(PixlObject {
            inner: Some(self.objects.remove(i).1),
        })
    }
}

/// A call on the libuv pool.
pub struct CallTask {
    name: String,
    request: Value,
    objects: Objects,
}

impl Task for CallTask {
    type Output = pixl_host::Reply;
    type JsValue = CallReply;

    fn compute(&mut self) -> Result<Self::Output> {
        pixl_host::call(&self.name, self.request.take(), &self.objects).map_err(engine_error)
    }

    fn resolve(&mut self, _env: Env, reply: Self::Output) -> Result<CallReply> {
        Ok(CallReply {
            json: reply.json,
            objects: reply.objects,
        })
    }
}

fn gathered(names: Vec<String>, objects: Option<Vec<&PixlObject>>) -> Result<Objects> {
    let given = objects.unwrap_or_default();
    if names.len() != given.len() {
        return Err(refused("objects", "needs one name for each object"));
    }
    let mut all = Objects::new();
    for (name, object) in names.iter().zip(given) {
        let held = object
            .inner
            .as_ref()
            .ok_or_else(|| refused(name, "this object was closed"))?;
        all.set(name, held.clone());
    }
    Ok(all)
}

/// Make call `name` with `objects[i]` under `names[i]`, off the JavaScript
/// thread. The promise settles only once the engine has stopped, cancelled
/// calls included.
#[napi(ts_return_type = "Promise<CallReply>")]
pub fn call(
    name: String,
    request: Value,
    names: Vec<String>,
    objects: Option<Vec<&PixlObject>>,
) -> Result<AsyncTask<CallTask>> {
    Ok(AsyncTask::new(CallTask {
        name,
        request,
        objects: gathered(names, objects)?,
    }))
}

/// [`call`] on the JavaScript thread, for calls that only compute a little:
/// it blocks until they end.
#[napi]
pub fn call_sync(
    name: String,
    request: Value,
    names: Vec<String>,
    objects: Option<Vec<&PixlObject>>,
) -> Result<CallReply> {
    let reply =
        pixl_host::call(&name, request, &gathered(names, objects)?).map_err(engine_error)?;
    Ok(CallReply {
        json: reply.json,
        objects: reply.objects,
    })
}

/// A compiled program playing block by block on the JavaScript thread that
/// owns it. JavaScript is no audio thread: a pause of the event loop is a gap
/// unless the host keeps enough blocks ahead (an `AudioWorklet` fed through a
/// shared ring is the usual way). A host with a native audio callback links
/// the engine's `pixl_audio::Runtime` instead.
#[napi]
pub struct AudioPlayer {
    runtime: Runtime,
}

/// The most frames one block may ask for.
const MAX_BLOCK: u32 = 1 << 20;

/// Play `program` (from the call `compile_audio`), which is used up by it.
/// Stopped, at frame 0.
#[napi]
pub fn audio_player(program: &PixlObject) -> Result<AudioPlayer> {
    Ok(AudioPlayer {
        runtime: Runtime::new(program_of(program)?),
    })
}

fn program_of(object: &PixlObject) -> Result<Box<pixl_engine::pixl_audio::Program>> {
    match object.live()? {
        Object::Program(p) => p.take("program").map_err(engine_error),
        other => Err(refused(
            "program",
            &format!("is {}, not an audio program", other.kind()),
        )),
    }
}

/// A whole number of frames, or the refusal.
fn frame_of(field: &str, at: f64) -> Result<i64> {
    if at.fract() == 0.0 && at.abs() <= 9_007_199_254_740_991.0 {
        Ok(at as i64)
    } else {
        Err(refused(field, "must be a whole number of frames"))
    }
}

#[napi]
impl AudioPlayer {
    #[napi]
    pub fn play(&mut self) {
        self.runtime.play();
    }

    /// The arrangement's notes are released; live ones and tails go on.
    #[napi]
    pub fn stop(&mut self) {
        self.runtime.stop();
    }

    /// Move to timeline frame `at`.
    #[napi]
    pub fn seek(&mut self, at: f64) -> Result<()> {
        self.runtime.seek(frame_of("at", at)?);
        Ok(())
    }

    /// Play `start..end` over and over once its end is reached.
    #[napi]
    pub fn set_loop(&mut self, start: f64, end: f64) -> Result<()> {
        let range = LoopRange {
            start: frame_of("start", start)?,
            end: frame_of("end", end)?,
        };
        if self.runtime.set_loop(Some(range)) {
            Ok(())
        } else {
            Err(refused("end", "must be past start"))
        }
    }

    #[napi]
    pub fn clear_loop(&mut self) {
        self.runtime.set_loop(None);
    }

    #[napi(getter)]
    pub fn playing(&self) -> bool {
        self.runtime.is_playing()
    }

    /// The timeline frame the next block starts at.
    #[napi(getter)]
    pub fn position(&self) -> f64 {
        self.runtime.position() as f64
    }

    /// Frames the sound comes out late by.
    #[napi(getter)]
    pub fn latency(&self) -> f64 {
        self.runtime.latency() as f64
    }

    /// The program's channels: `process` answers this many samples a frame.
    #[napi(getter)]
    pub fn channels(&self) -> u32 {
        u32::from(self.runtime.config().channels)
    }

    /// The next `frames` frames, interleaved. `input` is the host's sound for
    /// them, interleaved by `inputChannels` (an empty array and 0 for none),
    /// and `events` what its keys did: `{ at, channel, kind }`, with `at` in
    /// frames of this block.
    #[napi]
    pub fn process(
        &mut self,
        frames: u32,
        input: Float32Array,
        input_channels: u32,
        #[napi(ts_arg_type = "AudioEvent[]")] events: Value,
    ) -> Result<Float32Array> {
        if !(1..=MAX_BLOCK).contains(&frames) {
            return Err(refused("frames", "must be 1-1048576"));
        }
        let input_channels = u16::try_from(input_channels)
            .map_err(|_| refused("inputChannels", "must be at most 65535"))?;
        let events: Vec<Event> =
            serde_json::from_value(events).map_err(|e| refused("events", &e.to_string()))?;
        if let Some(i) = events.iter().position(|e| !e.playable()) {
            return Err(refused(
                &format!("events[{i}]"),
                "a NoteOn velocity is above 0 and at most 1, a bend finite",
            ));
        }
        let channels = usize::from(self.runtime.config().channels);
        let mut block = vec![0.0; frames as usize * channels];
        self.runtime
            .process(&input, input_channels, &events, &mut block);
        // What a swap replaced has faded out by now, or is still fading.
        drop(self.runtime.retired());
        Ok(Float32Array::new(block))
    }

    /// Play `program` from the next block on, fading over `fade` frames;
    /// units of the same id keep their state. Refused by `program` while the
    /// last swap still fades, or for another rate or channel count; the
    /// program is used up either way.
    #[napi]
    pub fn swap(&mut self, program: &PixlObject, fade: u32) -> Result<()> {
        self.runtime
            .swap(program_of(program)?, fade)
            .map_err(|r| refused("program", &format!("not taken: {:?}", r.why)))
    }
}
