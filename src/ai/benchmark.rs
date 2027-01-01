//! `benchmark()`: what a device can afford, measured, not guessed.
//!
//! A host runs this once per device (or after an OS or driver update) to
//! learn which models it can offer. The caller names the cases — each an
//! ONNX model on a provider, or its own runtime ([`ModelRef::Client`]), with
//! an input to feed it — how many runs, and the budgets. Per case the engine measures whether the provider registered
//! (and why not), the session's load time, the first run and the median
//! steady-state run, the peak resident memory above what the process held
//! before the case, the output shapes, and whether two steady runs gave the
//! same bits; and says against the budgets whether the case fits. It picks
//! nothing, caches nothing and leaves no session behind: a second call loads
//! again.
//!
//! A case that cannot run (its provider does not register, its model does
//! not load, its feed does not fit the graph) is reported with its error,
//! not thrown; a request that cannot be measured at all (no runtime, a
//! second runtime) is an error. So is a cancelled one: a host that stops
//! measuring gets `Cancelled`, never the cases measured so far.

use crate::ai::session::ModelSession;
use crate::ai::{ConditionValue, Conditioning, ModelRef, TensorSpec};
use crate::error::PixlError;

/// The cases to measure and what they must fit.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BenchmarkRequest {
    /// The cases, measured in order; at least one.
    pub cases: Vec<BenchmarkCase>,
    /// Runs per case, `1..=1000`. The first is reported on its own (it
    /// carries provider-side compilation); the median is over the rest.
    pub repeats: u32,
    /// What each case must stay within.
    pub budgets: Budgets,
    /// Stops the call when cancelled, from any thread: checked before each
    /// case, after its session loads and before each run, and a running
    /// model is stopped through ONNX Runtime's terminate flag (looked at
    /// every 5 ms). A session's load is looked at between its steps; the
    /// build itself, provider compilation included, runs to its end (ONNX
    /// Runtime cannot stop one). A cancelled benchmark is `PixlError::Cancelled { stage:
    /// "benchmark" }` and reports nothing. Never part of a preset.
    #[serde(skip)]
    pub cancel: Option<std::sync::Arc<crate::cancel::CancelToken>>,
    /// The sessions of the cases that are `ModelRef::Client`
    /// (`ModelSession::client`). A loaded ONNX model is refused
    /// (`sessions[i]`): a case measures its own load. Never part of a
    /// preset.
    #[serde(skip)]
    pub sessions: Vec<std::sync::Arc<ModelSession>>,
}

/// What a case must stay within to fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Budgets {
    /// Building the session, provider compilation included.
    pub max_load_ms: u64,
    /// The median steady-state run (the first run when `repeats` is 1).
    pub max_run_ms: u64,
    /// Peak resident memory above the process's before the case.
    pub max_memory_mb: u64,
}

/// One model on one provider, fed one way. The caller builds the
/// model × provider matrix; the engine measures what it is given.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BenchmarkCase {
    /// The caller's name for the case, echoed in its report.
    pub name: String,
    /// The model, and where it runs.
    pub model: ModelRef,
    /// What the model is fed.
    pub feed: BenchmarkFeed,
}

/// What a case's model is fed: deterministic synthetic values (a SplitMix64
/// sequence, the same on every call), never an image of the caller's.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum BenchmarkFeed {
    /// An image of `width × height` through `input` — the size a host
    /// would tile at — plus the conditioning the model takes, which must be
    /// `Stated` (there is no picture to measure noise on).
    Image {
        /// How the image tensor is laid out and scaled.
        input: TensorSpec,
        /// The image's width in pixels.
        width: u32,
        /// The image's height in pixels.
        height: u32,
        /// The model's other inputs.
        conditioning: Vec<Conditioning>,
    },
    /// Every input the model declares, at its declared shape, zero-filled.
    /// For a model with no image input or a fixed one; a case whose model
    /// has a dynamic dimension is reported as unrunnable this way.
    Declared,
    /// Every input the model declares, at the shape stated here, zero-filled:
    /// `Declared` with the dynamic dimensions named — a prompt decoder's
    /// points, say. Each input is named once; a dimension the model fixes
    /// must be stated as it is. A model input left out, an input the model
    /// lacks, another rank or another fixed dimension makes the case
    /// unrunnable, reported.
    Shapes {
        /// Each of the model's inputs with its shape.
        inputs: Vec<FeedInput>,
    },
}

/// One input of a `BenchmarkFeed::Shapes` feed.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FeedInput {
    /// The input's name in the model.
    pub name: String,
    /// Every dimension, at least 1; at most 2²⁸ elements in all.
    pub shape: Vec<u32>,
}

/// What one case measured.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct CaseReport {
    /// The case's `name`, echoed.
    pub name: String,
    /// The case's model, as it was asked for.
    pub model: ModelRef,
    /// The provider registered with the runtime. False with `error` set
    /// when it did not — the answer to "does this device have it". A
    /// client's runtime is always registered.
    pub registered: bool,
    /// Why the case could not run, when it could not.
    pub error: Option<String>,
    /// Building the session; 0 for a client's, which PIXL did not load.
    pub load_ms: Option<u64>,
    /// How the load used its CoreML cache (OBS-4), when the provider names
    /// one and the load got that far: a cold and a warm case side by side
    /// measure what the cache saves.
    pub coreml_cache: Option<crate::request::CoreMlCacheUse>,
    /// The first run's time in milliseconds; `None` when it did not run.
    pub first_run_ms: Option<u64>,
    /// The median of the runs after the first (the slower of the middle
    /// two for an even count); `None` with one repeat.
    pub median_run_ms: Option<u64>,
    /// Runs completed.
    pub runs: u32,
    /// Peak resident memory above the process's before the case, sampled
    /// every 5 ms while the case loads and runs. GPU and Neural Engine
    /// memory is not resident memory and is not in it. Memory an earlier
    /// case (or the host) freed can stay with the process's allocator and be
    /// reused without growing the resident set, so a case after a larger
    /// one can read low: for a model's whole footprint, measure it first in
    /// a fresh process.
    pub peak_memory_delta_mb: Option<f32>,
    /// How memory was read on this platform.
    pub memory_method: String,
    /// Every output's shape, in the model's order, from the first run.
    pub output_shapes: Vec<Vec<i64>>,
    /// The second and third runs' first output were the same bits. `None`
    /// with fewer than three repeats or a non-float first output.
    pub repeatable: Option<bool>,
    /// The case ran and stayed within every budget.
    pub fits: bool,
    /// Which budgets it did not fit, with the numbers.
    pub over: Vec<String>,
}

/// Every case, in the order asked.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct BenchmarkReport {
    /// One report per case, in the order asked.
    pub cases: Vec<CaseReport>,
    /// The ONNX Runtime release that ran the ONNX cases; `None` when there
    /// were none.
    pub runtime_version: Option<String>,
}

impl BenchmarkRequest {
    pub(crate) fn validate(&self) -> Result<(), PixlError> {
        if self.cases.is_empty() {
            return Err(PixlError::invalid("cases", "name at least one case"));
        }
        if !(1..=1000).contains(&self.repeats) {
            return Err(PixlError::invalid(
                "repeats",
                format!("must be 1–1000, got {}", self.repeats),
            ));
        }
        let mut runtime: Option<&str> = None;
        for (i, case) in self.cases.iter().enumerate() {
            let field = format!("cases[{i}]");
            case.model.validate(&format!("{field}.model"))?;
            crate::ai::one_runtime(&case.model, &mut runtime, &format!("{field}.model"))?;
            if let BenchmarkFeed::Shapes { inputs } = &case.feed {
                if inputs.is_empty() {
                    return Err(PixlError::invalid(
                        &format!("{field}.feed.inputs"),
                        "name every input the model takes",
                    ));
                }
                for (j, input) in inputs.iter().enumerate() {
                    let at = format!("{field}.feed.inputs[{j}]");
                    if input.name.is_empty() || inputs[..j].iter().any(|o| o.name == input.name) {
                        return Err(PixlError::invalid(
                            &format!("{at}.name"),
                            format!(
                                "`{}` must be a non-empty input name, named once",
                                input.name
                            ),
                        ));
                    }
                    let elements = input
                        .shape
                        .iter()
                        .try_fold(1u64, |a, &d| a.checked_mul(d as u64));
                    if input.shape.is_empty()
                        || input.shape.contains(&0)
                        || elements.is_none_or(|n| n > 1 << 28)
                    {
                        return Err(PixlError::invalid(
                            &format!("{at}.shape"),
                            format!(
                                "{:?}: every dimension at least 1, at most 2^28 elements",
                                input.shape
                            ),
                        ));
                    }
                }
            }
            if let BenchmarkFeed::Image {
                input,
                width,
                height,
                conditioning,
            } = &case.feed
            {
                input.validate(&format!("{field}.feed.input"))?;
                if !(1..=16384).contains(width) || !(1..=16384).contains(height) {
                    return Err(PixlError::invalid(
                        &format!("{field}.feed.width"),
                        format!("must be 1–16384 on each side, got {width}×{height}"),
                    ));
                }
                for (j, c) in conditioning.iter().enumerate() {
                    let value = match c {
                        Conditioning::Channel { value } | Conditioning::Tensor { value, .. } => {
                            value
                        }
                    };
                    match value {
                        ConditionValue::Stated { value } if value.is_finite() => {}
                        ConditionValue::Stated { value } => {
                            return Err(PixlError::invalid(
                                &format!("{field}.feed.conditioning[{j}].value"),
                                format!("must be finite, got {value}"),
                            ));
                        }
                        ConditionValue::MeasuredNoise { .. } => {
                            return Err(PixlError::invalid(
                                &format!("{field}.feed.conditioning[{j}].value"),
                                "a benchmark feeds synthetic values with no noise to measure — state the value",
                            ));
                        }
                    }
                }
            }
        }
        if let Some(i) = self
            .sessions
            .iter()
            .position(|s| matches!(s.model(), ModelRef::Onnx(_)))
        {
            return Err(PixlError::invalid(
                &format!("sessions[{i}]"),
                "is a loaded ONNX model, and a case measures its own load — pass a client's sessions alone",
            ));
        }
        let uses: Vec<(&ModelRef, String)> = self
            .cases
            .iter()
            .enumerate()
            .map(|(i, c)| (&c.model, format!("cases[{i}].model")))
            .collect();
        crate::ai::session::check(&self.sessions, &uses)
    }
}

/// Measure every case. An ONNX case is `NotImplemented` without the `enhance`
/// feature; a client's runs in every build.
pub fn benchmark(request: BenchmarkRequest) -> Result<BenchmarkReport, PixlError> {
    request.validate()?;
    run(request)
}

use measure::run;

mod measure {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Instant;

    use super::*;
    use crate::ai::port::{ElementType, Tensor, TensorData, TensorInfo};
    use crate::ai::runtime::{
        LoadedModel, StopOnDrop, build_session, element_of, load_runtime, run_until_cancelled,
        runtime_version,
    };
    use crate::ai::session::{Held, Sessions, acquire};
    use crate::ai::{TensorElement, TensorLayout, pack};
    use crate::cancel::Cancel;

    /// The stage a cancelled benchmark names.
    const STAGE: &str = "benchmark";

    /// Why a case stopped: a failure of its own, reported in the case
    /// (`registered`, the error), or the caller's cancel, which ends the call.
    enum Stopped {
        Case(bool, String),
        Cancelled(PixlError),
    }

    impl Stopped {
        /// A model error as the case reports it, or the cancel it was.
        fn of(e: PixlError) -> Stopped {
            match e {
                PixlError::Cancelled { .. } => Stopped::Cancelled(e),
                PixlError::Model { stage, detail } => {
                    Stopped::Case(true, format!("{stage}: {detail}"))
                }
                other => Stopped::Case(true, other.to_string()),
            }
        }
    }

    /// SplitMix64: the synthetic feed, the same on every call.
    fn splitmix(i: u64) -> u64 {
        let mut z = i.wrapping_add(0x9E37_79B9_7F4A_7C15);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn unit(i: u64) -> f32 {
        (splitmix(i) >> 40) as f32 / (1u64 << 24) as f32
    }

    /// A zero-filled tensor for input `i` at `shape`.
    fn zeros(i: &TensorInfo, shape: Vec<usize>) -> Result<Tensor<'static>, String> {
        let len: usize = shape.iter().product();
        let data = match &i.element {
            ElementType::F32 => TensorData::F32(vec![0.0; len].into()),
            ElementType::F16 => TensorData::F16(vec![half::f16::ZERO; len].into()),
            ElementType::I64 => TensorData::I64(vec![0; len].into()),
            ElementType::I32 => TensorData::I32(vec![0; len].into()),
            ElementType::U8 => TensorData::U8(vec![0; len].into()),
            ElementType::Bool => TensorData::Bool(vec![false; len].into()),
            ElementType::Other(what) => {
                return Err(format!("an input of {what}; PIXL feeds no such tensor"));
            }
        };
        Ok(Tensor {
            name: i.name.clone(),
            shape,
            data,
        })
    }

    /// The inputs a case feeds, named, built once and fed by reference.
    fn feed(session: &LoadedModel, feed: &BenchmarkFeed) -> Result<Vec<Tensor<'static>>, String> {
        let mut out = Vec::new();
        match feed {
            BenchmarkFeed::Declared => {
                for i in session.inputs() {
                    let dims = i.dims();
                    if dims.iter().any(|&d| d < 1) {
                        return Err(format!(
                            "`{}` is shaped {dims:?}, with a dynamic dimension; feed it with BenchmarkFeed::Image",
                            i.name
                        ));
                    }
                    let shape: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
                    out.push(zeros(i, shape)?);
                }
            }
            BenchmarkFeed::Shapes { inputs } => {
                for i in session.inputs() {
                    let Some(stated) = inputs.iter().find(|f| f.name == i.name) else {
                        return Err(format!(
                            "the model also takes `{}`, which the feed does not name",
                            i.name
                        ));
                    };
                    let dims = i.dims();
                    let fits = dims.len() == stated.shape.len()
                        && dims
                            .iter()
                            .zip(&stated.shape)
                            .all(|(&d, &s)| d < 1 || d == s as i64);
                    if !fits {
                        return Err(format!(
                            "`{}` is shaped {dims:?} in the model, and the feed states {:?}",
                            i.name, stated.shape
                        ));
                    }
                    let shape: Vec<usize> = stated.shape.iter().map(|&d| d as usize).collect();
                    out.push(zeros(i, shape)?);
                }
                if let Some(f) = inputs
                    .iter()
                    .find(|f| !session.inputs().iter().any(|i| i.name == f.name))
                {
                    return Err(format!("the model has no input `{}`", f.name));
                }
            }
            BenchmarkFeed::Image {
                input,
                width,
                height,
                conditioning,
            } => {
                let (w, h) = (*width as usize, *height as usize);
                let rgb: Vec<f32> = (0..(w * h * 3) as u64).map(unit).collect();
                let mut planes = Vec::new();
                let mut named = Vec::new();
                for c in conditioning {
                    match c {
                        Conditioning::Channel {
                            value: ConditionValue::Stated { value },
                        } => planes.push(*value),
                        Conditioning::Tensor {
                            name,
                            value: ConditionValue::Stated { value },
                        } => named.push((name.clone(), *value)),
                        _ => return Err("conditioning must be stated".into()),
                    }
                }
                let ch = 3 + planes.len();
                let shape = match input.layout {
                    TensorLayout::Nchw => vec![1, ch, h, w],
                    TensorLayout::Nhwc => vec![1, h, w, ch],
                };
                if !session.inputs().iter().any(|i| i.name == input.name) {
                    return Err(format!("the model has no input `{}`", input.name));
                }
                out.push(Tensor::floats(
                    &input.name,
                    shape,
                    pack(&rgb, w, h, input, &planes),
                    input.element,
                ));
                for i in session.inputs().iter().filter(|i| i.name != input.name) {
                    let Some((_, value)) = named.iter().find(|(n, _)| *n == i.name) else {
                        return Err(format!(
                            "the model also takes `{}`, which no conditioning names",
                            i.name
                        ));
                    };
                    // A free dimension is 1, and so is one stated as 0.
                    let shape: Vec<usize> = i.shape.iter().map(|d| d.unwrap_or(1).max(1)).collect();
                    let element = [TensorElement::F32, TensorElement::F16]
                        .into_iter()
                        .find(|&e| element_of(e) == i.element)
                        .ok_or_else(|| {
                            format!(
                                "an input of {:?}; PIXL fills f32 and f16 tensors",
                                i.element
                            )
                        })?;
                    let values = vec![*value; shape.iter().product()];
                    out.push(Tensor::floats(&i.name, shape, values, element));
                }
                if let Some((n, _)) = named
                    .iter()
                    .find(|(n, _)| !session.inputs().iter().any(|i| i.name == *n))
                {
                    return Err(format!("the model has no input `{n}`"));
                }
            }
        }
        Ok(out)
    }

    /// Resident memory now, in bytes, and how it was read.
    fn resident() -> Option<usize> {
        memory_stats::memory_stats().map(|m| m.physical_mem)
    }

    fn memory_method() -> &'static str {
        if cfg!(target_os = "linux") {
            "resident set (/proc/self/statm), sampled every 5 ms"
        } else if cfg!(target_os = "macos") {
            "resident size (task_info MACH_TASK_BASIC_INFO), sampled every 5 ms"
        } else if cfg!(target_os = "windows") {
            "working set (GetProcessMemoryInfo), sampled every 5 ms"
        } else {
            "resident memory as memory-stats reads it, sampled every 5 ms"
        }
    }

    /// The runs of one case after its session is built: times, shapes and
    /// whether the steady runs agree.
    struct Runs {
        times: Vec<u64>,
        shapes: Vec<Vec<i64>>,
        repeatable: Option<bool>,
    }

    fn run_case(
        session: &mut LoadedModel,
        inputs: &[Tensor<'static>],
        repeats: u32,
        cancel: Cancel,
    ) -> Result<Runs, Stopped> {
        let mut times = Vec::with_capacity(repeats as usize);
        let mut shapes = Vec::new();
        let mut steady: Vec<Vec<u32>> = Vec::new();
        let outputs: Vec<String> = session.outputs().iter().map(|o| o.name.clone()).collect();
        let wanted: Vec<&str> = outputs.iter().map(String::as_str).collect();
        for r in 0..repeats {
            let feed = inputs.iter().map(Tensor::view).collect();
            let started = Instant::now();
            let answers =
                run_until_cancelled(session, feed, &wanted, cancel, STAGE).map_err(Stopped::of)?;
            times.push(started.elapsed().as_millis() as u64);
            if r == 0 {
                shapes = answers
                    .iter()
                    .map(|t| t.shape.iter().map(|&d| d as i64).collect())
                    .collect();
            }
            if (1..=2).contains(&r) {
                match answers.first().map(|t| &t.data) {
                    Some(TensorData::F32(d)) => {
                        steady.push(d.iter().map(|x| x.to_bits()).collect())
                    }
                    Some(TensorData::F16(d)) => {
                        steady.push(d.iter().map(|x| u32::from(x.to_bits())).collect())
                    }
                    Some(
                        TensorData::I64(_)
                        | TensorData::I32(_)
                        | TensorData::U8(_)
                        | TensorData::Bool(_),
                    )
                    | None => {}
                }
            }
        }
        let repeatable = (steady.len() == 2).then(|| steady[0] == steady[1]);
        Ok(Runs {
            times,
            shapes,
            repeatable,
        })
    }

    fn median(mut v: Vec<u64>) -> Option<u64> {
        if v.is_empty() {
            return None;
        }
        v.sort_unstable();
        Some(v[v.len() / 2])
    }

    pub(super) fn run(request: BenchmarkRequest) -> Result<BenchmarkReport, PixlError> {
        let cancel = Cancel::of(request.cancel.as_ref());
        cancel.check(STAGE)?;
        // One library for them all (`validate`), named by the first.
        if let Some((i, m)) = request
            .cases
            .iter()
            .enumerate()
            .find_map(|(i, c)| match &c.model {
                ModelRef::Onnx(m) => Some((i, m)),
                ModelRef::Client { .. } => None,
            })
        {
            load_runtime(&m.runtime_library, &format!("cases[{i}].model"))?;
        }
        let mut reports = Vec::with_capacity(request.cases.len());
        for (i, case) in request.cases.iter().enumerate() {
            cancel.check(STAGE)?;
            reports.push(measure_case(
                case,
                &format!("cases[{i}].model"),
                &request,
                cancel,
            )?);
        }
        let onnx = |c: &BenchmarkCase| matches!(c.model, ModelRef::Onnx(_));
        Ok(BenchmarkReport {
            cases: reports,
            runtime_version: runtime_version().filter(|_| request.cases.iter().any(onnx)),
        })
    }

    fn measure_case(
        case: &BenchmarkCase,
        field: &str,
        request: &BenchmarkRequest,
        cancel: Cancel,
    ) -> Result<CaseReport, PixlError> {
        let budgets = &request.budgets;
        let mut report = CaseReport {
            name: case.name.clone(),
            model: case.model.clone(),
            registered: false,
            coreml_cache: None,
            error: None,
            load_ms: None,
            first_run_ms: None,
            median_run_ms: None,
            runs: 0,
            peak_memory_delta_mb: None,
            memory_method: memory_method().to_string(),
            output_shapes: Vec::new(),
            repeatable: None,
            fits: false,
            over: Vec::new(),
        };
        let baseline = resident();
        let stop = AtomicBool::new(false);
        let outcome = std::thread::scope(|scope| {
            let sampler = scope.spawn(|| {
                let mut peak = baseline.unwrap_or(0);
                while !stop.load(Ordering::Relaxed) {
                    if let Some(now) = resident() {
                        peak = peak.max(now);
                    }
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
                resident().map_or(peak, |now| peak.max(now))
            });
            let stopper = StopOnDrop(&stop);
            let started = Instant::now();
            let ready = match &case.model {
                ModelRef::Onnx(m) => build_session(m, field, (cancel, STAGE)).map(|built| {
                    let load_ms = started.elapsed().as_millis() as u64;
                    (
                        Held::Owned(Box::new(built.session)),
                        load_ms,
                        built.coreml_cache,
                    )
                }),
                ModelRef::Client { .. } => {
                    let sessions = Sessions::of(&request.sessions);
                    acquire(&case.model, sessions, field, (cancel, STAGE))
                        .map(|(held, _)| (held, 0, None))
                }
            };
            let outcome = match ready {
                // A cancel between the load's steps ends the call.
                Err(e @ PixlError::Cancelled { .. }) => Err(Stopped::Cancelled(e)),
                Err(e) => Err(Stopped::Case(
                    !matches!(&e, PixlError::Model { stage, .. } if stage.starts_with("register")),
                    e.to_string(),
                )),
                Ok((mut session, load_ms, coreml_cache)) => {
                    report.load_ms = Some(load_ms);
                    report.coreml_cache = coreml_cache;
                    let result = cancel
                        .check(STAGE)
                        .map_err(Stopped::Cancelled)
                        .and_then(|()| {
                            feed(&session, &case.feed).map_err(|e| Stopped::Case(true, e))
                        })
                        .and_then(|inputs| {
                            run_case(&mut session, &inputs, request.repeats, cancel)
                        });
                    drop(session);
                    result
                }
            };
            drop(stopper);
            let peak = sampler.join().ok();
            (outcome, peak)
        });
        let (outcome, peak) = outcome;
        if let (Some(before), Some(peak)) = (baseline, peak) {
            report.peak_memory_delta_mb = Some(peak.saturating_sub(before) as f32 / 1048576.0);
        }
        match outcome {
            Err(Stopped::Cancelled(e)) => return Err(e),
            Err(Stopped::Case(registered, error)) => {
                report.registered = registered;
                report.error = Some(error);
                report.over.push("did not run".into());
            }
            Ok(runs) => {
                report.registered = true;
                report.runs = runs.times.len() as u32;
                report.first_run_ms = runs.times.first().copied();
                report.median_run_ms = median(runs.times[1..].to_vec());
                report.output_shapes = runs.shapes;
                report.repeatable = runs.repeatable;
                let load = report.load_ms.unwrap_or(u64::MAX);
                if load > budgets.max_load_ms {
                    report
                        .over
                        .push(format!("load {load} ms > {} ms", budgets.max_load_ms));
                }
                let run = report
                    .median_run_ms
                    .or(report.first_run_ms)
                    .unwrap_or(u64::MAX);
                if run > budgets.max_run_ms {
                    report
                        .over
                        .push(format!("run {run} ms > {} ms", budgets.max_run_ms));
                }
                match report.peak_memory_delta_mb {
                    Some(mb) if mb > budgets.max_memory_mb as f32 => report
                        .over
                        .push(format!("memory {mb:.1} MB > {} MB", budgets.max_memory_mb)),
                    Some(_) => {}
                    None => report
                        .over
                        .push("memory could not be read on this platform".into()),
                }
                report.fits = report.over.is_empty();
            }
        }
        Ok(report)
    }
}

#[cfg(all(test, not(feature = "enhance")))]
mod tests {
    use super::*;
    use crate::ai::{GraphOptimisation, OnnxModel, SessionSpec};
    use crate::request::ExecutionProvider;

    #[test]
    fn without_the_model_runtime_it_is_not_implemented() {
        let err = benchmark(BenchmarkRequest {
            cases: vec![BenchmarkCase {
                name: "x".into(),
                model: ModelRef::Onnx(OnnxModel {
                    model_path: "m.onnx".into(),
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
                }),
                feed: BenchmarkFeed::Declared,
            }],
            repeats: 1,
            budgets: Budgets {
                max_load_ms: 1,
                max_run_ms: 1,
                max_memory_mb: 1,
            },
            cancel: None,
            sessions: Vec::new(),
        })
        .unwrap_err();
        assert!(matches!(err, PixlError::NotImplemented { .. }), "{err:?}");
    }
}
