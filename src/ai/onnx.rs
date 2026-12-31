//! ONNX Runtime, loaded and driven exactly as a request describes: one
//! implementation of the seam every model runs behind
//! (`runtime::LoadedModel`), and all that the `enhance` feature holds.
//!
//! The runtime library is loaded once per process ([`load_runtime`]); a
//! session is built with the named provider (a provider that fails to
//! register fails the request; which nodes a registered one runs, and which
//! fall to the CPU provider, is ONNX Runtime's and is not reported), the
//! named thread count, graph optimisation and determinism
//! ([`build_session`]). It
//! is fed and read as the port's own tensors ([`run`]).

use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use ort::session::builder::GraphOptimizationLevel;
use ort::session::{Session, SessionInputValue, SessionOutputs};
use ort::value::{Outlet, PrimitiveTensorElementType, TensorElementType, TensorRef, ValueType};

use super::port::{ElementType, ModelDescription, Tensor, TensorData, TensorInfo};
use super::runtime::{Built, LoadedModel, StopOnDrop, stage};
use super::{GraphOptimisation, ModelRan, OnnxModel};
use crate::error::PixlError;
use crate::request::{CoreMlCacheUse, CoreMlFormat, CoreMlUnits, ExecutionProvider};

/// What this process's one ONNX Runtime load came to. ONNX Runtime can be
/// loaded once; a later request naming a different library is refused
/// rather than quietly served by the first.
enum Runtime {
    /// Loaded from `path` (as the caller wrote it), reporting `version`.
    /// `_library` is PIXL's own handle, opened to check the file before ort
    /// saw it and never closed: unloading ONNX Runtime under ort would
    /// leave ort holding a dangling library.
    Loaded {
        path: String,
        version: String,
        _library: libloading::Library,
        /// Libraries loaded ahead of it on its behalf (Windows: the
        /// `DirectML.dll` beside it), kept open with it.
        _companions: Vec<libloading::Library>,
    },
    /// ort was asked to load `path` and could not. ort 2.0.0-rc.13 keeps
    /// the library in a once-cell that a failed load leaves marked complete
    /// and empty, so asking it again — for any path — reads an uninitialised
    /// handle. Every later request is refused with the first failure instead.
    Failed { path: String, detail: String },
}

static RUNTIME: Mutex<Option<Runtime>> = Mutex::new(None);

/// Whether the loaded runtime has a DirectML provider, asked once. ort
/// 2.0.0-rc.13 caches `GetExecutionProviderApi("DML")` in the same kind of
/// once-cell: after a runtime without DirectML has said no, a second
/// registration reads an uninitialised pointer and takes the process down.
/// So PIXL asks once and answers every later DirectML request itself.
static DIRECTML: OnceLock<bool> = OnceLock::new();

/// How often a running model looks at a cancel token.
const WATCH_EVERY: std::time::Duration = std::time::Duration::from_millis(5);

/// Feed `inputs` to `session` and read the outputs named in `wanted` back,
/// in that order, stopping the run if `cancel` is set while it runs.
///
/// Without a token this is `session.run`, nothing more. With one, the run
/// gets its own `RunOptions` and a scoped thread looks at the token every 5
/// ms; once it is set the thread raises ONNX Runtime's terminate flag, which
/// the runtime reads between graph nodes (a provider that runs the whole
/// graph as one node finishes it first), and the run's failure is
/// `Cancelled`. A run the token never stops computes exactly what
/// `session.run` computes: the options carry nothing but the flag.
pub(crate) fn run(
    session: &mut Session,
    inputs: &[Tensor<'_>],
    wanted: &[&str],
    cancel: crate::cancel::Cancel<'_>,
    at: &str,
) -> Result<Vec<Tensor<'static>>, PixlError> {
    use std::sync::atomic::{AtomicBool, Ordering};

    let feed = inputs
        .iter()
        .map(|t| Ok((t.name.as_str(), fed(t)?)))
        .collect::<Result<Vec<_>, PixlError>>()?;
    let read = |outputs: SessionOutputs<'_>| wanted.iter().map(|n| answered(&outputs, n)).collect();
    if !cancel.watched() {
        return read(session.run(feed).map_err(|e| stage("run", e))?);
    }
    let options = ort::session::RunOptions::new().map_err(|e| stage("run", e))?;
    let finished = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let watcher = scope.spawn(|| {
            while !finished.load(Ordering::Acquire) {
                if cancel.requested() {
                    // A flag that cannot be raised leaves the run to finish,
                    // and the check after it stops the call.
                    let _ = options.terminate();
                    return;
                }
                std::thread::park_timeout(WATCH_EVERY);
            }
        });
        let stopper = StopOnDrop(&finished);
        let ran = session.run_with_options(feed, &options);
        drop(stopper);
        watcher.thread().unpark();
        match ran {
            Err(_) if cancel.requested() => Err(PixlError::Cancelled {
                stage: at.to_string(),
            }),
            Err(e) => Err(stage("run", e)),
            Ok(outputs) => {
                cancel.check(at)?;
                read(outputs)
            }
        }
    })
}

/// One input as ONNX Runtime takes it: a view of the tensor's own samples.
fn fed<'t>(t: &'t Tensor<'_>) -> Result<SessionInputValue<'t>, PixlError> {
    fn view<'t, T: PrimitiveTensorElementType + Clone + std::fmt::Debug + 'static>(
        shape: &[usize],
        data: &'t [T],
    ) -> ort::Result<SessionInputValue<'t>> {
        TensorRef::from_array_view((shape.to_vec(), data)).map(Into::into)
    }
    match &t.data {
        TensorData::F32(d) => view(&t.shape, d),
        TensorData::F16(d) => view(&t.shape, d),
        TensorData::I64(d) => view(&t.shape, d),
        TensorData::I32(d) => view(&t.shape, d),
        TensorData::U8(d) => view(&t.shape, d),
        TensorData::Bool(d) => view(&t.shape, d),
    }
    .map_err(|e| stage("run", format!("feeding `{}`: {e}", t.name)))
}

/// The output `name`, copied out of ONNX Runtime's memory.
fn answered(outputs: &SessionOutputs<'_>, name: &str) -> Result<Tensor<'static>, PixlError> {
    fn copy<T: PrimitiveTensorElementType + Clone>(
        out: &ort::value::DynValue,
        name: &str,
    ) -> Result<(Vec<usize>, std::borrow::Cow<'static, [T]>), PixlError> {
        let (shape, data) = out
            .try_extract_tensor::<T>()
            .map_err(|e| stage("run", format!("reading `{name}`: {e}")))?;
        let shape = shape
            .iter()
            .map(|&d| usize::try_from(d))
            .collect::<Result<_, _>>()
            .map_err(|_| stage("run", format!("`{name}` came back shaped {shape:?}")))?;
        Ok((shape, data.to_vec().into()))
    }
    let out = outputs
        .get(name)
        .ok_or_else(|| stage("run", format!("the model produced no `{name}` output")))?;
    let (shape, data) = match element_of(out.dtype()) {
        ElementType::F32 => copy(out, name).map(|(s, d)| (s, TensorData::F32(d))),
        ElementType::F16 => copy(out, name).map(|(s, d)| (s, TensorData::F16(d))),
        ElementType::I64 => copy(out, name).map(|(s, d)| (s, TensorData::I64(d))),
        ElementType::I32 => copy(out, name).map(|(s, d)| (s, TensorData::I32(d))),
        ElementType::U8 => copy(out, name).map(|(s, d)| (s, TensorData::U8(d))),
        ElementType::Bool => copy(out, name).map(|(s, d)| (s, TensorData::Bool(d))),
        ElementType::Other(what) => Err(stage(
            "run",
            format!("`{name}` is {what}, which PIXL does not read"),
        )),
    }?;
    Ok(Tensor {
        name: name.to_string(),
        shape,
        data,
    })
}

/// ONNX Runtime's element in the port's terms.
fn element_of(ty: &ValueType) -> ElementType {
    match ty.tensor_type() {
        Some(TensorElementType::Float32) => ElementType::F32,
        Some(TensorElementType::Float16) => ElementType::F16,
        Some(TensorElementType::Int64) => ElementType::I64,
        Some(TensorElementType::Int32) => ElementType::I32,
        Some(TensorElementType::Uint8) => ElementType::U8,
        Some(TensorElementType::Bool) => ElementType::Bool,
        Some(other) => ElementType::Other(format!("{other:?}")),
        None => ElementType::Other("not a tensor".into()),
    }
}

/// What a graph declares and states, in the port's terms.
fn describe(session: &Session) -> Result<ModelDescription, PixlError> {
    let info = |outlets: &[Outlet]| {
        outlets
            .iter()
            .map(|o| TensorInfo {
                name: o.name().to_string(),
                element: element_of(o.dtype()),
                shape: o.dtype().tensor_shape().map_or(Vec::new(), |s| {
                    s.iter().map(|&d| usize::try_from(d).ok()).collect()
                }),
            })
            .collect()
    };
    let read = |e| {
        stage(
            "inspect-model",
            format!("reading the graph's metadata: {e}"),
        )
    };
    let metadata = session.metadata().map_err(read)?;
    let stated = metadata
        .custom_keys()
        .map_err(read)?
        .into_iter()
        .filter_map(|k| metadata.custom(&k).map(|v| (k, v)))
        .collect();
    Ok(ModelDescription {
        inputs: info(session.inputs()),
        outputs: info(session.outputs()),
        metadata: stated,
    })
}

/// Load the runtime at `path`, or confirm it is the one already loaded.
/// `field` names the request's model for the refusal.
///
/// The library is opened and checked here first — it loads, it is ONNX
/// Runtime, it is new enough — so a mistyped or wrong path is an `Io` error
/// the caller can correct in the same process; only a library that passes
/// is handed to ort, whose own failure cannot be retried (see [`Runtime`]).
pub(crate) fn load_runtime(path: &str, field: &str) -> Result<(), PixlError> {
    let mut loaded = RUNTIME.lock().map_err(|_| {
        stage(
            "load-runtime",
            "the runtime loader lock was poisoned by an earlier panic",
        )
    })?;
    match loaded.as_ref() {
        Some(Runtime::Loaded { path: current, .. }) if current == path => Ok(()),
        Some(Runtime::Loaded { path: current, .. }) => Err(PixlError::invalid(
            &format!("{field}.runtime_library"),
            format!(
                "ONNX Runtime is already loaded from {current} in this process and cannot be swapped for {path}; a process loads one runtime for its lifetime"
            ),
        )),
        Some(Runtime::Failed {
            path: failed,
            detail,
        }) => Err(stage(
            "load-runtime",
            format!(
                "loading ONNX Runtime from {failed} failed earlier in this process ({detail}), and ort cannot load a runtime again after a failed load; restart the process"
            ),
        )),
        None => {
            let resolved = resolve(path);
            let (library, companions, version) =
                check_library(&resolved).map_err(|detail| PixlError::Io {
                    path: path.to_string(),
                    detail,
                })?;
            match ort::init_from(&resolved) {
                Ok(env) => {
                    // `commit` is false when an environment already exists —
                    // a host that uses ort itself. The library is loaded
                    // either way.
                    let _ = env.commit();
                    *loaded = Some(Runtime::Loaded {
                        path: path.to_string(),
                        version,
                        _library: library,
                        _companions: companions,
                    });
                    Ok(())
                }
                Err(e) => {
                    let detail = format!("could not load ONNX Runtime: {e}");
                    *loaded = Some(Runtime::Failed {
                        path: path.to_string(),
                        detail: detail.clone(),
                    });
                    Err(PixlError::Io {
                        path: path.to_string(),
                        detail,
                    })
                }
            }
        }
    }
}

/// Where ort will look for `path`: as given when absolute, else beside the
/// executable if a file is there, else as given (the loader's own search).
/// PIXL checks that file and hands ort the same one.
fn resolve(path: &str) -> PathBuf {
    let given = Path::new(path);
    if given.is_absolute() {
        return given.to_path_buf();
    }
    std::env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|dir| dir.join(given)))
        .filter(|beside| beside.exists())
        .unwrap_or_else(|| given.to_path_buf())
}

/// Open the runtime at `path`, and anything it needs loaded first.
///
/// On Windows a library's own imports are found through the *executable's*
/// directory, then System32, then PATH — not beside the library — unless it
/// is loaded with `LOAD_WITH_ALTERED_SEARCH_PATH`, which puts its directory
/// first. And the DirectML build of ONNX Runtime loads `DirectML.dll` by name
/// only when the DirectML provider is first used, when that flag no longer
/// applies and System32's older copy would win. A module already loaded under
/// a name answers every later lookup of that name, so a `DirectML.dll` beside
/// the runtime is loaded first, by its full path. Elsewhere the library is
/// opened as it is.
fn open_runtime(path: &Path) -> Result<(libloading::Library, Vec<libloading::Library>), String> {
    let failed = |what: &Path, e: libloading::Error| match std::error::Error::source(&e) {
        // libloading's own message is only "dlopen failed"; the loader's
        // reason is its source.
        Some(why) => format!("could not load {}: {e}: {why}", what.display()),
        None => format!("could not load {}: {e}", what.display()),
    };
    #[cfg(windows)]
    {
        use libloading::os::windows::{LOAD_WITH_ALTERED_SEARCH_PATH, Library};
        let mut companions = Vec::new();
        if let Some(dml) = path
            .parent()
            .map(|dir| dir.join("DirectML.dll"))
            .filter(|p| p.exists())
        {
            // SAFETY: loading a DLL runs its initialisers; this is the
            // DirectML library shipped beside the runtime the caller named,
            // loaded for that runtime to use.
            let lib = unsafe { Library::load_with_flags(&dml, LOAD_WITH_ALTERED_SEARCH_PATH) }
                .map_err(|e| failed(&dml, e))?;
            companions.push(lib.into());
        }
        // SAFETY: as in `check_library` — the runtime the caller named.
        let lib = unsafe { Library::load_with_flags(path, LOAD_WITH_ALTERED_SEARCH_PATH) }
            .map_err(|e| failed(path, e))?;
        Ok((lib.into(), companions))
    }
    #[cfg(not(windows))]
    {
        // SAFETY: opening a shared library runs its initialisers; `path` is
        // the runtime the caller named for exactly this purpose.
        let lib = unsafe { libloading::Library::new(path) }.map_err(|e| failed(path, e))?;
        Ok((lib, Vec::new()))
    }
}

/// A loaded library, whatever loaded it alongside, and the version it reports.
type Checked = (libloading::Library, Vec<libloading::Library>, String);

/// Open the library at `path` (with [`open_runtime`]) and check it is an
/// ONNX Runtime ort can drive: it exports `OrtGetApiBase`, and it serves the
/// C API version this build of ort was generated against
/// (`ort::MINOR_VERSION`). Returns the open handles and the version it
/// reports, or why not.
fn check_library(path: &Path) -> Result<Checked, String> {
    let (library, companions) = open_runtime(path)?;
    // SAFETY: `library` is the runtime the caller named, open above.
    // `OrtGetApiBase` is ONNX Runtime's documented C entry point: no arguments, a pointer to a
    // static struct. `GetVersionString` returns a static NUL-terminated
    // string, copied here and never freed; `GetApi` returns a pointer to a
    // static table or null for a version the library does not serve, and
    // is only compared with null. The symbol is dropped before the handle
    // is returned, and the handle outlives every use of the library.
    unsafe {
        let version = {
            let get: libloading::Symbol<
                unsafe extern "system" fn() -> *const ort::sys::OrtApiBase,
            > = library.get(b"OrtGetApiBase\0").map_err(|_| {
                format!(
                    "{} is not ONNX Runtime: it exports no OrtGetApiBase",
                    path.display()
                )
            })?;
            let base = get();
            if base.is_null() {
                return Err("OrtGetApiBase returned no API".to_string());
            }
            let s = ((*base).GetVersionString)();
            let version = if s.is_null() {
                String::new()
            } else {
                std::ffi::CStr::from_ptr(s).to_string_lossy().into_owned()
            };
            if ((*base).GetApi)(ort::MINOR_VERSION).is_null() {
                return Err(format!(
                    "ONNX Runtime {version} does not serve C API version {}; PIXL needs ONNX Runtime 1.{} or newer",
                    ort::MINOR_VERSION,
                    ort::MINOR_VERSION
                ));
            }
            version
        };
        if version.is_empty() {
            return Err("the library does not report its version".to_string());
        }
        Ok((library, companions, version))
    }
}

/// The path and version of the loaded runtime, if one is loaded.
fn loaded_runtime() -> Option<(String, String)> {
    match RUNTIME.lock().ok()?.as_ref()? {
        Runtime::Loaded { path, version, .. } => Some((path.clone(), version.clone())),
        Runtime::Failed { .. } => None,
    }
}

/// The version the loaded runtime reports; `None` before one is loaded.
pub(crate) fn runtime_version() -> Option<String> {
    loaded_runtime().map(|(_, v)| v)
}

fn provider_name(p: &ExecutionProvider) -> &'static str {
    match p {
        ExecutionProvider::Cpu => "cpu",
        ExecutionProvider::CoreMl { .. } => "coreml",
        ExecutionProvider::Cuda { .. } => "cuda",
        ExecutionProvider::DirectMl { .. } => "directml",
    }
}

/// An ONNX Runtime session that, once it has dropped, asks the C allocator
/// to hand the memory it freed back to the operating system (Pass 130). The
/// release is the last field, so it runs after the session is gone.
pub(crate) struct OwnedSession {
    session: Session,
    _release: Release,
}

impl std::ops::Deref for OwnedSession {
    type Target = Session;
    fn deref(&self) -> &Session {
        &self.session
    }
}

impl std::ops::DerefMut for OwnedSession {
    fn deref_mut(&mut self) -> &mut Session {
        &mut self.session
    }
}

struct Release;

impl Drop for Release {
    fn drop(&mut self) {
        release_free_memory();
    }
}

/// Hand freed heap memory back to the operating system. glibc keeps what a
/// dropped session freed (0.4 to 2.8 GB after SAM 3's encoder, varying by
/// cycle) until `malloc_trim`; after it, 0.16 GB, every cycle (Pass 130's
/// measurement, Linux). macOS: `malloc_zone_pressure_relief` on every zone
/// (not measured yet: the Mac check is deferred). Elsewhere nothing. Never
/// changes a sample; it costs the allocator one walk of its free lists.
fn release_free_memory() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    {
        unsafe extern "C" {
            fn malloc_trim(pad: usize) -> i32;
        }
        // SAFETY: glibc's `malloc_trim` takes a pad in bytes and only
        // returns free pages of the allocator's own heaps to the kernel.
        unsafe {
            malloc_trim(0);
        }
    }
    #[cfg(target_os = "macos")]
    {
        unsafe extern "C" {
            fn malloc_zone_pressure_relief(zone: *mut std::ffi::c_void, goal: usize) -> usize;
        }
        // SAFETY: a null zone asks libmalloc to relieve every zone; a goal
        // of 0 is "as much as possible". It touches only free memory.
        unsafe {
            malloc_zone_pressure_relief(std::ptr::null_mut(), 0);
        }
    }
}

/// A CoreML cache's fields checked against the disk (OBS-4), before the
/// runtime library is loaded: the caller's directory exists and the file's
/// SHA-256 is the one stated. The file's length and modification time at
/// hashing are kept, to be compared once the session has read the file.
struct VerifiedCache {
    dir: PathBuf,
    hash_ms: u64,
    stamp: FileStamp,
}

/// A file's length and modification time: what [`build_session`] compares
/// before and after ONNX Runtime reads a hashed file.
#[derive(PartialEq)]
struct FileStamp {
    len: u64,
    modified: Option<std::time::SystemTime>,
}

fn file_stamp(path: &str) -> Result<FileStamp, PixlError> {
    let meta = std::fs::metadata(path).map_err(|e| PixlError::Io {
        path: path.to_string(),
        detail: e.to_string(),
    })?;
    Ok(FileStamp {
        len: meta.len(),
        modified: meta.modified().ok(),
    })
}

/// The cache's directory and digest, verified; `None` without a cache. Needs
/// no runtime, so a bad field is refused before the library loads.
fn verify_coreml_cache(model: &OnnxModel, field: &str) -> Result<Option<VerifiedCache>, PixlError> {
    let ExecutionProvider::CoreMl {
        cache: Some(cache), ..
    } = &model.provider
    else {
        return Ok(None);
    };
    let at = format!("{field}.provider.CoreMl.cache");
    let dir = Path::new(&cache.dir);
    if !dir.is_dir() {
        return Err(PixlError::invalid(
            &format!("{at}.dir"),
            format!(
                "`{}` is not an existing directory; the host makes the cache's directory, the engine only its keyed subdirectories",
                cache.dir
            ),
        ));
    }
    let stamp = file_stamp(&model.model_path)?;
    let hashed = Instant::now();
    let digest = super::session::file_sha256(&model.model_path)?;
    let hash_ms = hashed.elapsed().as_millis() as u64;
    if digest != cache.sha256 || file_stamp(&model.model_path)? != stamp {
        return Err(PixlError::invalid(
            &format!("{at}.sha256"),
            format!(
                "{} has SHA-256 {digest}, not the {} stated (or it changed while it was hashed); the cache is keyed by the file it compiles, so the stated digest must be the file's",
                model.model_path, cache.sha256
            ),
        ));
    }
    Ok(Some(VerifiedCache {
        dir: dir.to_path_buf(),
        hash_ms,
        stamp,
    }))
}

/// The verified cache's keyed subdirectory, made when it is not there yet.
/// The key names the ONNX Runtime version, so this runs once it is loaded.
fn keyed_coreml_cache(
    model: &OnnxModel,
    verified: &VerifiedCache,
    field: &str,
) -> Result<CoreMlCacheUse, PixlError> {
    let key = super::coreml_cache_key(model, &runtime_version().unwrap_or_default())
        .ok_or_else(|| stage("coreml-cache", "no cache key for a cached CoreML provider"))?;
    let path = verified.dir.join(&key);
    let existed = std::fs::read_dir(&path).is_ok_and(|mut d| d.next().is_some());
    std::fs::create_dir_all(&path).map_err(|e| {
        PixlError::invalid(
            &format!("{field}.provider.CoreMl.cache.dir"),
            format!(
                "the cache's subdirectory {} cannot be made ({e}); the directory must be writable",
                path.display()
            ),
        )
    })?;
    Ok(CoreMlCacheUse {
        key,
        path: path.to_string_lossy().into_owned(),
        existed,
        hash_ms: verified.hash_ms,
    })
}

/// A session built exactly as `model` says, with how long loading took,
/// provider-side compilation included.
///
/// `cancel` is looked at between the load's steps (`Cancelled { stage: at
/// }`): before the runtime is loaded, before the graph is probed, before the
/// session is built, and after it is built (the built session is dropped).
/// The build itself — ONNX Runtime's `CreateSession`: reading the graph,
/// optimising it, and the provider's compile (CoreML's can take minutes) —
/// cannot be stopped: ONNX Runtime's terminate flag is a `RunOptions` flag,
/// read only by a run, and it offers nothing for a session being created.
/// Only ending the process stops a compile already running.
pub(crate) fn build_session(
    model: &OnnxModel,
    field: &str,
    (cancel, at): (crate::cancel::Cancel, &str),
) -> Result<Built, PixlError> {
    let start = Instant::now();
    cancel.check(at)?;
    // The cache's fields first: they need no runtime, and a refusal by
    // field must not hide behind a runtime that fails to load.
    let verified = verify_coreml_cache(model, field)?;
    load_runtime(&model.runtime_library, field)?;
    let coreml_cache = verified
        .as_ref()
        .map(|v| keyed_coreml_cache(model, v, field))
        .transpose()?;
    if let ExecutionProvider::DirectMl { .. } = model.provider
        && !*DIRECTML.get_or_init(|| ort::ep::directml::api().is_some())
    {
        let (path, version) = loaded_runtime().unwrap_or_default();
        return Err(stage(
            "register directml provider",
            format!(
                "the ONNX Runtime {version} loaded from {path} was built without the DirectML provider"
            ),
        ));
    }
    let provider = match &model.provider {
        ExecutionProvider::Cpu => ort::ep::CPU::default()
            .with_arena_allocator(model.session.cpu_arena)
            .build(),
        ExecutionProvider::CoreMl {
            units,
            format,
            static_shapes,
            low_precision_gpu,
            cache: _,
        } => {
            let coreml = ort::ep::CoreML::default()
                .with_compute_units(match *units {
                    CoreMlUnits::All => ort::ep::coreml::ComputeUnits::All,
                    CoreMlUnits::CpuAndNeuralEngine => {
                        ort::ep::coreml::ComputeUnits::CPUAndNeuralEngine
                    }
                    CoreMlUnits::CpuAndGpu => ort::ep::coreml::ComputeUnits::CPUAndGPU,
                    CoreMlUnits::CpuOnly => ort::ep::coreml::ComputeUnits::CPUOnly,
                })
                .with_model_format(match *format {
                    CoreMlFormat::MlProgram => ort::ep::coreml::ModelFormat::MLProgram,
                    CoreMlFormat::NeuralNetwork => ort::ep::coreml::ModelFormat::NeuralNetwork,
                })
                .with_static_input_shapes(*static_shapes)
                .with_low_precision_accumulation_on_gpu(*low_precision_gpu);
            match &coreml_cache {
                Some(c) => coreml.with_model_cache_dir(&c.path).build(),
                None => coreml.build(),
            }
        }
        ExecutionProvider::Cuda { device } => ort::ep::CUDA::default()
            .with_device_id(*device as i32)
            .build(),
        ExecutionProvider::DirectMl { device } => ort::ep::DirectML::default()
            .with_device_id(*device as i32)
            .build(),
    }
    // A provider that fails to register must fail the request. The
    // alternative is ort's default: silently run on the CPU instead.
    .error_on_failure();
    let name = provider_name(&model.provider);
    let level = match model.session.optimisation {
        GraphOptimisation::Disable => GraphOptimizationLevel::Disable,
        GraphOptimisation::Basic => GraphOptimizationLevel::Level1,
        GraphOptimisation::Extended => GraphOptimizationLevel::Level2,
        GraphOptimisation::All => GraphOptimizationLevel::All,
    };
    // Both checks read the graph from a probe of its own, before the real
    // session (and its provider) is built: a refusal by field, never an
    // ONNX Runtime or CoreML failure first.
    let static_coreml = matches!(
        model.provider,
        ExecutionProvider::CoreMl {
            static_shapes: true,
            ..
        }
    );
    if static_coreml || !model.session.dimensions.is_empty() {
        cancel.check(at)?;
        let probe = probe_session(model)?;
        check_dimension_names(&probe, model, field)?;
        if static_coreml {
            check_static_shapes(&probe, model, field)?;
        }
    }
    // The CPU arena is a session option ONNX Runtime's CPU provider sets;
    // another provider still keeps its CPU-side tensors on the CPU, so the
    // CPU provider follows it with the caller's arena (ONNX Runtime appends
    // the CPU provider last in any case).
    let mut providers = vec![provider];
    if model.provider != ExecutionProvider::Cpu {
        providers.push(
            ort::ep::CPU::default()
                .with_arena_allocator(model.session.cpu_arena)
                .build()
                .error_on_failure(),
        );
    }
    let mut builder = Session::builder()
        .map_err(|e| stage("build-session", e))?
        .with_execution_providers(providers)
        .map_err(|e| stage(&format!("register {name} provider"), e))?
        .with_intra_threads(model.session.threads as usize)
        .map_err(|e| stage("build-session", e))?
        .with_optimization_level(level)
        .map_err(|e| stage("build-session", e))?
        .with_deterministic_compute(model.session.deterministic)
        .map_err(|e| stage("build-session", e))?
        .with_intra_op_spinning(model.session.intra_op_spinning)
        .map_err(|e| stage("build-session", e))?;
    for d in &model.session.dimensions {
        builder = builder
            .with_dimension_override(&d.name, i64::from(d.value))
            .map_err(|e| stage("build-session", e))?;
    }
    cancel.check(at)?;
    let session = builder
        .commit_from_file(&model.model_path)
        .map_err(|e| stage("load-model", format!("{}: {e}", model.model_path)))?;
    // The hashed file is the one compiled: a file replaced or rewritten
    // between the hash and ONNX Runtime's read changes its length or its
    // modification time (a rewrite that keeps both is not caught; the host
    // owns the file and must not rewrite it in place while it loads).
    if let Some(v) = &verified
        && file_stamp(&model.model_path)? != v.stamp
    {
        return Err(PixlError::invalid(
            &format!("{field}.provider.CoreMl.cache.sha256"),
            format!(
                "{} changed while it loaded; the compile in the cache may not be the verified file's (remove {} and load again)",
                model.model_path,
                coreml_cache
                    .as_ref()
                    .map_or(String::new(), |c| c.path.clone())
            ),
        ));
    }
    let session = OwnedSession {
        session,
        _release: Release,
    };
    // A cancel that came during the build drops what was built.
    cancel.check(at)?;
    let description = describe(&session)?;
    Ok(Built {
        session: LoadedModel::onnx(
            session,
            description,
            ModelRan::Onnx {
                file: model.file_name(),
                provider: model.provider.clone(),
                runtime_version: runtime_version().unwrap_or_default(),
            },
        ),
        load_ms: start.elapsed().as_millis() as u64,
        coreml_cache,
    })
}

/// The graph opened on its own to read its inputs: the CPU, no graph
/// optimisation, one thread, dropped before the real session is built. A
/// second parse of the graph, paid only when `dimensions` is stated or
/// CoreML's `static_shapes` is asked for. Its spinning is off, fixed, not
/// the caller's `intra_op_spinning`: it runs nothing and is dropped at once.
fn probe_session(model: &OnnxModel) -> Result<Session, PixlError> {
    Session::builder()
        .map_err(|e| stage("build-session", e))?
        .with_optimization_level(GraphOptimizationLevel::Disable)
        .map_err(|e| stage("build-session", e))?
        .with_intra_threads(1)
        .map_err(|e| stage("build-session", e))?
        .with_intra_op_spinning(false)
        .map_err(|e| stage("build-session", e))?
        .commit_from_file(&model.model_path)
        .map_err(|e| stage("load-model", format!("{}: {e}", model.model_path)))
}

/// CoreML's `static_shapes` takes a graph whole only with every input
/// dimension fixed: by the graph, or by name in `session.dimensions`. A free
/// dimension the export left unnamed cannot be fixed.
fn check_static_shapes(probe: &Session, model: &OnnxModel, field: &str) -> Result<(), PixlError> {
    let fixed = |name: &str| model.session.dimensions.iter().any(|d| d.name == name);
    let mut free: Vec<String> = Vec::new();
    for input in probe.inputs() {
        if let ValueType::Tensor {
            shape,
            dimension_symbols,
            ..
        } = input.dtype()
        {
            let open: Vec<String> = shape
                .iter()
                .zip(dimension_symbols.iter())
                .filter(|(d, s)| **d < 0 && (s.is_empty() || !fixed(s)))
                .map(|(_, s)| {
                    if s.is_empty() {
                        "an unnamed one".to_string()
                    } else {
                        format!("`{s}`")
                    }
                })
                .collect();
            if !open.is_empty() {
                free.push(format!("`{}` ({})", input.name(), open.join(", ")));
            }
        }
    }
    if free.is_empty() {
        return Ok(());
    }
    Err(PixlError::invalid(
        &format!("{field}.provider"),
        format!(
            "CoreML's `static_shapes` takes the graph only with every input dimension fixed; \
             still free: {} (fix them by name in `session.dimensions`; the roster names each \
             graph's, and a dimension the export left unnamed cannot be fixed)",
            free.join("; ")
        ),
    ))
}

/// Every name in `model.session.dimensions` is a free dimension of the
/// graph's inputs. ONNX Runtime ignores an override whose name the graph does
/// not have, and once applied reports the dimension fixed with no name, so
/// the names are read from the probe, before the real session is built.
fn check_dimension_names(probe: &Session, model: &OnnxModel, field: &str) -> Result<(), PixlError> {
    let mut named: Vec<String> = Vec::new();
    for input in probe.inputs() {
        if let ValueType::Tensor {
            dimension_symbols, ..
        } = input.dtype()
        {
            for s in dimension_symbols.iter().filter(|s| !s.is_empty()) {
                if !named.contains(s) {
                    named.push(s.clone());
                }
            }
        }
    }
    for (i, d) in model.session.dimensions.iter().enumerate() {
        if !named.contains(&d.name) {
            return Err(PixlError::invalid(
                &format!("{field}.session.dimensions[{i}].name"),
                format!(
                    "the graph's inputs have no dimension `{}`; they name {}",
                    d.name,
                    if named.is_empty() {
                        "none".to_string()
                    } else {
                        named
                            .iter()
                            .map(|n| format!("`{n}`"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    }
                ),
            ));
        }
    }
    Ok(())
}
