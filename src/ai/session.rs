//! A model the caller keeps ready between calls: an ONNX model it loaded, or
//! its own runtime ([`ModelSession::client`], Port A).
//!
//! Building an ONNX Runtime session reads and compiles the model, which
//! takes from tens of milliseconds to seconds (LaMa: 3 s on the CPU). A call
//! that names a model builds one and drops it when it returns, so nothing
//! outlives the call. A host that runs the same model again and again — a
//! prompt decoder on every drag of a box, a remover on every stroke — loads
//! it once as a [`ModelSession`] and hands it to each request in its
//! `sessions` list.
//!
//! The engine still keeps nothing of its own: the session is the caller's
//! object, made when the caller asks and gone when the caller drops it. A
//! request runs a model on a session only where the model's [`ModelRef`]
//! equals the session's exactly; a session no model of the request matches
//! is refused by `sessions[i]`, so a mistyped path or thread count is an
//! error rather than a quiet second load.
//!
//! One session runs one model call at a time, whoever runs it. ONNX Runtime's
//! `run` needs the session to itself, so calls that reach the same session together queue
//! behind its lock, and each report states how long it waited. A host that
//! wants two runs at once loads two sessions.

use std::fmt;
use std::sync::Arc;

use super::port::ModelRuntime;
use super::runtime::{LoadedModel, build_session};
use super::{ModelRef, OnnxModel, absent};
use crate::cancel::{Cancel, CancelToken};
use crate::error::PixlError;
use crate::request::ExecutionProvider;

/// A loaded model: the session `ModelRef` describes, built once and kept
/// until the caller drops it.
///
/// A request uses it for every model whose `ModelRef` equals [`model`]
/// exactly, in place of loading the file again; that model's report then
/// says `model_load_ms: 0` and how long the call waited for the session.
/// The graph is still checked against the request's description on every
/// call — a session is a loaded file, not a promise about how it is used.
///
/// [`model`]: ModelSession::model
pub struct ModelSession {
    model: ModelRef,
    load_ms: u64,
    /// The model file's length and modification time when it was loaded:
    /// its digest, taken later, is refused if the file has changed since.
    /// `None` for a client's model, which has no file.
    stamp: Option<(u64, Option<std::time::SystemTime>)>,
    /// The model file's SHA-256, taken the first time a call needs it.
    sha256: std::sync::OnceLock<String>,
    session: std::sync::Mutex<LoadedModel>,
    /// How the load used a CoreML cache, when the provider names one.
    coreml_cache: Option<crate::request::CoreMlCacheUse>,
}

impl ModelSession {
    /// Load the model `model` describes, exactly as a request would: the
    /// runtime library (once per process, as for any request), the provider,
    /// the threads, the graph optimisation and determinism. Refused by
    /// `model.*` for a malformed `ModelRef`; `NotImplemented` without the
    /// `enhance` feature.
    ///
    /// `cancel` (the caller's, or `None`) is looked at between the load's
    /// steps — before the runtime is loaded, before the graph is probed,
    /// before the session is built and after it — and a cancelled load
    /// returns `Cancelled { stage: "load" }` with nothing kept. What it cannot
    /// stop is ONNX Runtime building the session, the provider's compile
    /// included (CoreML's can take minutes): ONNX Runtime has no flag for a
    /// session being created (its terminate flag is read only by a run), so
    /// the call returns once that build has finished, and only ending the
    /// process stops it sooner. A host that must be able to stop a compile
    /// at once loads models in a process it can kill.
    ///
    /// A `ModelRef::Client` is refused by `model`: PIXL loads no client's
    /// model, its session is [`client`](Self::client)'s.
    pub fn load(model: ModelRef, cancel: Option<Arc<CancelToken>>) -> Result<Arc<Self>, PixlError> {
        model.validate("model")?;
        match model {
            ModelRef::Onnx(m) => load_session(m, Cancel::of(cancel.as_ref())),
            ModelRef::Client { .. } => Err(PixlError::invalid(
                "model",
                "a client's model runs on the client's own runtime, which PIXL cannot load — make its session with ModelSession::client",
            )),
        }
    }

    /// A client's own runtime as the session of the model `id` at `version`
    /// (Port A): every request model that is `ModelRef::Client` with the same
    /// two runs on it, in any build. Its description is read here, once.
    ///
    /// Refused by `model.id` or `model.version` when empty, and by
    /// `runtime.inputs[i]` or `runtime.outputs[i]` for a description with a
    /// nameless or repeated tensor, an element PIXL does not carry, or no
    /// output.
    pub fn client(
        id: &str,
        version: &str,
        runtime: Arc<dyn ModelRuntime>,
    ) -> Result<Arc<Self>, PixlError> {
        let model = ModelRef::Client {
            id: id.to_string(),
            version: version.to_string(),
        };
        model.validate("model")?;
        Ok(Arc::new(ModelSession {
            session: std::sync::Mutex::new(LoadedModel::client(runtime, id, version)?),
            model,
            load_ms: 0,
            stamp: None,
            sha256: std::sync::OnceLock::new(),
            coreml_cache: None,
        }))
    }

    /// The `ModelRef` it was loaded from: a request's model runs on this
    /// session exactly when its `ModelRef` equals this one.
    pub fn model(&self) -> ModelRef {
        self.model.clone()
    }

    /// How long loading took, provider-side compilation included; 0 for a
    /// client's model, which PIXL did not load.
    pub fn load_ms(&self) -> u64 {
        self.load_ms
    }

    /// How the load used its CoreML cache (OBS-4): the keyed subdirectory,
    /// whether it held an earlier compile, and how long verifying the
    /// file's SHA-256 took. `None` unless the provider is CoreML with a
    /// `cache`.
    pub fn coreml_cache(&self) -> Option<crate::request::CoreMlCacheUse> {
        self.coreml_cache.clone()
    }
}

fn load_session(model: OnnxModel, cancel: Cancel) -> Result<Arc<ModelSession>, PixlError> {
    let stamp = held::stamp(&model.model_path);
    let built = build_session(&model, "model", (cancel, "load"))?;
    // A cached CoreML load verified the file's digest already: kept, so a
    // call that records it does not hash the file again.
    let sha256 = std::sync::OnceLock::new();
    if let ExecutionProvider::CoreMl {
        cache: Some(cache), ..
    } = &model.provider
        && built.coreml_cache.is_some()
        && held::stamp(&model.model_path) == stamp
    {
        let _ = sha256.set(cache.sha256.clone());
    }
    Ok(Arc::new(ModelSession {
        stamp,
        model: ModelRef::Onnx(model),
        load_ms: built.load_ms,
        sha256,
        session: std::sync::Mutex::new(built.session),
        coreml_cache: built.coreml_cache,
    }))
}

/// Two sessions are equal only when they are the same session: a request
/// compares equal to itself, never to one holding another loaded copy.
impl PartialEq for ModelSession {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl fmt::Debug for ModelSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ModelSession")
            .field("model", &self.model)
            .field("load_ms", &self.load_ms)
            .finish_non_exhaustive()
    }
}

/// A request's `sessions`, as the stages that load models carry them: cheap
/// to copy, and empty when the request names none.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Sessions<'a>(&'a [Arc<ModelSession>]);

impl<'a> Sessions<'a> {
    /// No sessions: every model is loaded for the call.
    #[cfg(all(test, feature = "enhance"))]
    pub(crate) const NONE: Sessions<'static> = Sessions(&[]);

    pub(crate) fn of(sessions: &'a [Arc<ModelSession>]) -> Self {
        Sessions(sessions)
    }

    /// The session whose `ModelRef` equals `model`, and its index.
    fn find(self, model: &ModelRef) -> Option<(usize, &'a ModelSession)> {
        self.0
            .iter()
            .enumerate()
            .find(|(_, s)| s.model == *model)
            .map(|(i, s)| (i, &**s))
    }
}

/// Check a request's `sessions` against the models it will run (`uses`: each
/// `ModelRef` and the field that names it): no two sessions of one model,
/// none that no model matches, and every model able to run: a client's has
/// its session here, and an ONNX one a build that carries ONNX Runtime.
/// Static — before a byte is read.
pub(crate) fn check(
    sessions: &[Arc<ModelSession>],
    uses: &[(&ModelRef, String)],
) -> Result<(), PixlError> {
    for (j, s) in sessions.iter().enumerate() {
        if let Some(i) = sessions[..j].iter().position(|o| o.model == s.model) {
            return Err(PixlError::invalid(
                &format!("sessions[{j}]"),
                format!(
                    "loads the same model as sessions[{i}] ({}); a request runs each model on one session",
                    s.model.label()
                ),
            ));
        }
        if !uses.iter().any(|(m, _)| **m == s.model) {
            let named = if uses.is_empty() {
                "this request runs no model".to_string()
            } else {
                format!(
                    "its models are {}",
                    uses.iter()
                        .map(|(m, f)| format!("{f} ({})", m.label()))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            };
            return Err(PixlError::invalid(
                &format!("sessions[{j}]"),
                format!(
                    "matches no model of the request ({}): a session serves a model whose ModelRef equals its own exactly — path, runtime library, provider and session spec, or a client's id and version; {named}",
                    s.model.label()
                ),
            ));
        }
    }
    for (model, field) in uses {
        match model {
            ModelRef::Onnx(_) if cfg!(feature = "enhance") => {}
            ModelRef::Onnx(_) => return Err(absent(field)),
            ModelRef::Client { .. } if sessions.iter().any(|s| s.model == **model) => {}
            ModelRef::Client { .. } => return Err(no_session(model, field)),
        }
    }
    Ok(())
}

/// The sessions among `sessions` that serve one of `models`: what a graph's
/// node hands a call that refuses a session it has no use for, since a
/// render's sessions are every node's.
pub(crate) fn serving(
    sessions: &[Arc<ModelSession>],
    models: &[&ModelRef],
) -> Vec<Arc<ModelSession>> {
    sessions
        .iter()
        .filter(|s| models.iter().any(|m| **m == s.model))
        .cloned()
        .collect()
}

/// A client's model asked for with no runtime to run it.
fn no_session(model: &ModelRef, field: &str) -> PixlError {
    PixlError::invalid(
        field,
        format!(
            "{} runs on the client's own runtime, and no session of the request is it — pass its ModelSession::client in `sessions`",
            model.label()
        ),
    )
}

#[cfg(feature = "enhance")]
pub(crate) use held::file_sha256;
pub(crate) use held::{Held, Loaded, acquire, identity, stamp_of};

mod held {
    use std::cell::RefCell;
    use std::ops::{Deref, DerefMut};
    use std::sync::MutexGuard;
    use std::time::Instant;

    use super::{ModelSession, Sessions, no_session};
    use crate::ai::runtime::{LoadedModel, build_session, stage};
    use crate::ai::{ModelIdentity, ModelRan, ModelRef};
    use crate::cancel::Cancel;
    use crate::error::PixlError;

    thread_local! {
        /// The sessions this thread holds. Model calls run on the calling
        /// thread, so a second `acquire` of a held session here would wait
        /// for itself; it is refused instead.
        static HELD: RefCell<Vec<usize>> = const { RefCell::new(Vec::new()) };
    }

    /// A caller's session, locked for one model use.
    pub(crate) struct Locked<'a> {
        guard: MutexGuard<'a, LoadedModel>,
        key: usize,
    }

    impl Drop for Locked<'_> {
        fn drop(&mut self) {
            HELD.with(|h| h.borrow_mut().retain(|&k| k != self.key));
        }
    }

    /// The session one model use runs on: built for the call, or a caller's,
    /// held for as long as this lives.
    pub(crate) enum Held<'a> {
        Owned(Box<LoadedModel>),
        Locked(Locked<'a>),
    }

    impl Deref for Held<'_> {
        type Target = LoadedModel;
        fn deref(&self) -> &LoadedModel {
            match self {
                Held::Owned(s) => s,
                Held::Locked(l) => &l.guard,
            }
        }
    }

    impl DerefMut for Held<'_> {
        fn deref_mut(&mut self) -> &mut LoadedModel {
            match self {
                Held::Owned(s) => s,
                Held::Locked(l) => &mut l.guard,
            }
        }
    }

    /// A file's length and modification time.
    pub(super) fn stamp(path: &str) -> Option<(u64, Option<std::time::SystemTime>)> {
        std::fs::metadata(path)
            .ok()
            .map(|m| (m.len(), m.modified().ok()))
    }

    /// The SHA-256 of the file at `path`, lowercase hex, read in 1 MiB
    /// pieces.
    pub(crate) fn file_sha256(path: &str) -> Result<String, PixlError> {
        use sha2::Digest;
        use std::io::Read;
        let io = |e: std::io::Error| PixlError::Io {
            path: path.to_string(),
            detail: e.to_string(),
        };
        let mut file = std::fs::File::open(path).map_err(io)?;
        let mut hasher = sha2::Sha256::new();
        let mut buf = vec![0u8; 1 << 20];
        loop {
            let n = file.read(&mut buf).map_err(io)?;
            if n == 0 {
                break;
            }
            hasher.update(&buf[..n]);
        }
        Ok(hex(&hasher.finalize()))
    }

    pub(crate) fn hex(bytes: &[u8]) -> String {
        bytes.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// A file's stamp (length and modification time), for a caller that
    /// hashes a file and then loads it: the same stamp before and after
    /// is the evidence the loaded file is the hashed one.
    pub(crate) fn stamp_of(path: &str) -> Option<(u64, Option<std::time::SystemTime>)> {
        stamp(path)
    }

    /// Which model exactly `model` is, and how long finding out took: a
    /// client's id and version as they stand, or the SHA-256 of an ONNX
    /// file — the caller's session's, taken once and kept, or the file's now.
    /// A session whose file has changed since it was loaded is refused — its
    /// digest would describe a model it is not running.
    pub(crate) fn identity(
        model: &ModelRef,
        sessions: Sessions,
        field: &str,
    ) -> Result<(ModelIdentity, u64), PixlError> {
        let started = Instant::now();
        let file = match model {
            ModelRef::Onnx(m) => m,
            ModelRef::Client { id, version } => {
                let client = ModelIdentity::Client {
                    id: id.clone(),
                    version: version.clone(),
                };
                return Ok((client, 0));
            }
        };
        let hashed = |sha256: String| {
            let took = started.elapsed().as_millis() as u64;
            (ModelIdentity::File { sha256 }, took)
        };
        let Some((i, session)) = sessions.find(model) else {
            return Ok(hashed(file_sha256(&file.model_path)?));
        };
        if let Some(digest) = session.sha256.get() {
            let sha256 = digest.clone();
            return Ok((ModelIdentity::File { sha256 }, 0));
        }
        let changed = || {
            stage(
                "hash-model",
                format!(
                    "{} changed after sessions[{i}] loaded it, so its digest would not describe the model the session runs; load the session again ({field})",
                    file.model_path
                ),
            )
        };
        if session.stamp.is_some() && stamp(&file.model_path) != session.stamp {
            return Err(changed());
        }
        let digest = file_sha256(&file.model_path)?;
        // Checked again after the read: a file replaced during the hash
        // would otherwise be kept as the loaded session's digest.
        if session.stamp.is_some() && stamp(&file.model_path) != session.stamp {
            return Err(changed());
        }
        let _ = session.sha256.set(digest.clone());
        Ok(hashed(digest))
    }

    /// How a model use got its session, and what it is.
    #[derive(Debug, Clone)]
    pub(crate) struct Loaded {
        /// The model, as a report names it.
        pub ran: ModelRan,
        /// Building the session; 0 on a caller's session.
        pub load_ms: u64,
        /// On a caller's session, how long the call waited for it.
        pub wait_ms: Option<u64>,
    }

    /// How often a call waiting for a caller's session looks at its token.
    const WAIT_WATCH: std::time::Duration = std::time::Duration::from_millis(5);

    /// The session for `model`: the caller's whose `ModelRef` equals it, once
    /// no other call is running on it, else an ONNX one built now (a
    /// client's model with no session is refused by `field`). `field` names the
    /// request's model for a refusal. `cancel` stops the build between its
    /// steps ([`build_session`]) and the wait for a caller's session: with a
    /// token, the wait tries the lock every 5 ms and looks at the token in
    /// between (`Cancelled { stage: at }`); without one it blocks on the lock.
    pub(crate) fn acquire<'a>(
        model: &ModelRef,
        sessions: Sessions<'a>,
        field: &str,
        (cancel, at): (Cancel, &str),
    ) -> Result<(Held<'a>, Loaded), PixlError> {
        let Some((i, session)) = sessions.find(model) else {
            let built = match model {
                ModelRef::Onnx(m) => build_session(m, field, (cancel, at))?,
                ModelRef::Client { .. } => return Err(no_session(model, field)),
            };
            let ran = built.session.ran().clone();
            return Ok((
                Held::Owned(Box::new(built.session)),
                Loaded {
                    ran,
                    load_ms: built.load_ms,
                    wait_ms: None,
                },
            ));
        };
        let key = session as *const ModelSession as usize;
        if HELD.with(|h| h.borrow().contains(&key)) {
            return Err(stage(
                "session",
                format!("{field} would wait for sessions[{i}], which this call already holds"),
            ));
        }
        let waiting = Instant::now();
        let poisoned = || {
            PixlError::invalid(
                &format!("sessions[{i}]"),
                "an earlier call panicked while running on this session; load a new one",
            )
        };
        cancel.check(at)?;
        let guard = if cancel.watched() {
            loop {
                match session.session.try_lock() {
                    Ok(guard) => break guard,
                    Err(std::sync::TryLockError::Poisoned(_)) => return Err(poisoned()),
                    Err(std::sync::TryLockError::WouldBlock) => {
                        cancel.check(at)?;
                        std::thread::park_timeout(WAIT_WATCH);
                    }
                }
            }
        } else {
            session.session.lock().map_err(|_| poisoned())?
        };
        let wait_ms = waiting.elapsed().as_millis() as u64;
        HELD.with(|h| h.borrow_mut().push(key));
        let ran = guard.ran().clone();
        Ok((
            Held::Locked(Locked { guard, key }),
            Loaded {
                ran,
                load_ms: 0,
                wait_ms: Some(wait_ms),
            },
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::{GraphOptimisation, SessionSpec};
    use crate::request::ExecutionProvider;

    fn model(path: &str) -> ModelRef {
        ModelRef::Onnx(OnnxModel {
            model_path: path.into(),
            runtime_library: "libonnxruntime.so".into(),
            provider: ExecutionProvider::Cpu,
            session: SessionSpec {
                threads: 1,
                optimisation: GraphOptimisation::All,
                deterministic: true,
                intra_op_spinning: false,
                cpu_arena: true,
                dimensions: Vec::new(),
            },
        })
    }

    #[test]
    fn a_malformed_model_is_refused_before_anything_loads() {
        assert!(matches!(
            ModelSession::load(model(""), None),
            Err(PixlError::InvalidRequest { field, .. }) if field == "model.model_path"
        ));
    }

    #[cfg(not(feature = "enhance"))]
    #[test]
    fn without_the_runtime_a_session_is_not_implemented() {
        assert!(matches!(
            ModelSession::load(model("m.onnx"), None),
            Err(PixlError::NotImplemented { .. })
        ));
    }

    #[cfg(feature = "enhance")]
    #[test]
    fn a_load_cancelled_before_it_starts_loads_nothing() {
        // The token is looked at before the runtime is touched, so a missing
        // runtime and model never matter.
        let token = CancelToken::new();
        token.cancel();
        assert!(matches!(
            ModelSession::load(model("/nonexistent/m.onnx"), Some(token)),
            Err(PixlError::Cancelled { stage }) if stage == "load"
        ));
    }
}
