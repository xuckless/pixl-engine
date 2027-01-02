//! Parallelism at the caller's size.
//!
//! The caller states how the pixel work is threaded, as one [`Threads`]
//! value: either a count the engine turns into scoped threads that end
//! before the call returns ([`Threads::Scoped`]), or a caller-owned
//! [`Pool`] it created once and reuses across calls ([`Threads::Pool`]).
//! PIXL owns no pool of its own and never decides how many threads to use:
//! every request that does pixel work names its `Threads`, and the work is
//! cut into runs handed to that many threads. Nothing is global.
//!
//! The runs are contiguous and whole — whole pixels, or whole rows — and the
//! arithmetic inside each is exactly the arithmetic of the single-threaded
//! loop, so the result is bit-identical whatever `Threads` is. That is the
//! contract every caller of these helpers keeps: no reduction whose order
//! depends on the split (sums of floats are combined per run and then in run
//! order, or kept in integers).

use std::any::Any;
use std::marker::PhantomData;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicU64, AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread::Thread;
use std::time::Duration;

use crate::error::PixlError;

/// Below this many units per run a thread costs more than it saves, so the
/// work is cut into fewer runs. A statement about overhead, not about the
/// result: the output is identical either way.
pub(crate) const MIN_UNITS_PER_RUN: usize = 4096;

/// The runs a thread may take, one after the other: the cores of one machine are
/// not all as fast, and with one run each all would wait for the slowest.
const RUNS_PER_THREAD: usize = 4;

/// How a call's pixel work is threaded, stated by the caller as one value.
/// `1..=1024` workers on either variant; the count never changes a sample.
#[derive(Clone)]
pub enum Threads {
    /// `u32` threads (1..=1024) for the call: the caller's and scoped ones,
    /// joined before it returns. Nothing persists between calls.
    Scoped(u32),
    /// The caller-owned [`Pool`] (created by [`Pool::new`] with 1..=1024
    /// workers) runs the call's runs on its own threads, reused across
    /// calls. Only work handed this value runs there: a helper still on a
    /// worker count (many graph nodes, `Resample` among them) spawns that
    /// many scoped threads for the call. The pool stays the caller's: PIXL
    /// keeps no reference to it after the call returns.
    Pool(Arc<Pool>),
}

impl std::fmt::Debug for Threads {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Threads::Scoped(n) => write!(f, "Scoped({n})"),
            Threads::Pool(p) => write!(f, "Pool(workers={})", p.workers()),
        }
    }
}

impl Threads {
    /// The worker count: the `Scoped` count (threads), or the pool's
    /// worker count (threads). At least 1 for a validated value; `0` only
    /// for a `Scoped(0)` nobody validated yet, which [`Self::validate`]
    /// refuses by field.
    pub fn workers(&self) -> usize {
        match self {
            Threads::Scoped(n) => *n as usize,
            Threads::Pool(p) => p.workers() as usize,
        }
    }

    /// Refuse a count outside `1..=1024` (threads) by `field`. A pool was
    /// validated when the caller created it, so it always passes.
    pub fn validate(&self, field: &str) -> Result<(), PixlError> {
        match self {
            Threads::Scoped(n) if !(1..=1024).contains(n) => Err(PixlError::invalid(
                field,
                format!("must be 1..=1024 threads, got {n}"),
            )),
            Threads::Scoped(_) | Threads::Pool(_) => Ok(()),
        }
    }
}

/// One unit of pool work: a leaf closure with no return value (its result
/// travels through the slot the submitter closed over).
type Job = Box<dyn FnOnce() + Send + 'static>;

/// A caller-owned thread pool: `workers` threads (1..=1024) created by
/// [`Pool::new`], running the leaf closures submitted through `Threads`
/// helpers until the pool is dropped, when the queue is closed and every
/// worker is joined. Create it once, name it in each request that should
/// reuse it (`Threads::Pool(pool.clone())`), and drop it when done.
///
/// A job is a leaf closure: it does its slice of work and returns. It does
/// not submit further work to this pool and wait for it — a nested render
/// runs on its calling thread (the thread that submitted the outer work
/// helps drain the queue, see the `map_*_min` helpers, so a job that does
/// submit cannot deadlock the pool, but nesting is the caller's stated
/// structure, not a pattern to rely on). A panicking job does not kill its
/// worker: the panic is caught into the job's result slot and re-raised on
/// the submitting thread, in run order, after every job was drained.
pub struct Pool {
    /// The queue's sender; `None` once the pool is closing (drop), so a
    /// late submit runs its job on the submitting thread instead.
    sender: Mutex<Option<mpsc::Sender<Job>>>,
    /// The queue's receiver, shared by the workers and by any submitting
    /// thread helping to drain it.
    receiver: Arc<Mutex<mpsc::Receiver<Job>>>,
    /// The workers, joined when the pool is dropped; `None` once taken.
    handles: Mutex<Option<Vec<std::thread::JoinHandle<()>>>>,
    /// Worker threads, for [`Self::workers`].
    workers: u32,
}

impl std::fmt::Debug for Pool {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Pool(workers={})", self.workers)
    }
}

impl Pool {
    /// Create a pool of `workers` threads (1..=1024), refused by `threads`
    /// outside that range. No work runs until a request names the pool.
    pub fn new(workers: u32) -> Result<Arc<Pool>, PixlError> {
        if !(1..=1024).contains(&workers) {
            return Err(PixlError::invalid(
                "threads",
                format!("must be 1..=1024 threads, got {workers}"),
            ));
        }
        let (sender, receiver) = mpsc::channel::<Job>();
        let receiver = Arc::new(Mutex::new(receiver));
        let mut handles = Vec::with_capacity(workers as usize);
        for _ in 0..workers {
            let receiver = Arc::clone(&receiver);
            match std::thread::Builder::new().spawn(move || worker_loop(receiver)) {
                Ok(handle) => handles.push(handle),
                Err(e) => {
                    // Close the queue so the workers already started drain
                    // and exit, join them, then refuse by `threads`.
                    drop(sender);
                    for handle in handles {
                        let _ = handle.join();
                    }
                    return Err(PixlError::invalid(
                        "threads",
                        format!("could not start {workers} worker threads: {e}"),
                    ));
                }
            }
        }
        Ok(Arc::new(Pool {
            sender: Mutex::new(Some(sender)),
            receiver,
            handles: Mutex::new(Some(handles)),
            workers,
        }))
    }

    /// The pool's worker count (threads), the `workers` it was created with.
    pub fn workers(&self) -> u32 {
        self.workers
    }

    /// Queue `job`; after the pool starts closing, run it on this thread.
    fn submit(&self, job: Job) {
        // Send under the lock, then run any fallback job after releasing
        // it, so an inline job never runs while the sender is locked.
        let fallback = {
            let sender = match self.sender.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            match sender.as_ref() {
                Some(sender) => match sender.send(job) {
                    Ok(()) => None,
                    Err(disconnected) => Some(disconnected.0),
                },
                None => Some(job),
            }
        };
        if let Some(job) = fallback {
            job();
        }
    }
}

impl Drop for Pool {
    /// Close the queue, then join every worker: workers drain the queued
    /// jobs first (a closed channel still delivers what it holds), so drop
    /// neither hangs nor abandons a job a submitter is waiting on — and a
    /// submitter holds `Threads::Pool(Arc<Pool>)`, so the last drop cannot
    /// happen while a call is still submitting.
    fn drop(&mut self) {
        match self.sender.lock() {
            Ok(mut sender) => {
                *sender = None;
            }
            Err(poisoned) => {
                *poisoned.into_inner() = None;
            }
        }
        let handles = match self.handles.lock() {
            Ok(mut handles) => handles.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(handles) = handles {
            for handle in handles {
                // Workers run only catch_unwind-wrapped jobs, so a join
                // failure here would be a worker's own panic while
                // shutting down; drop has nowhere to raise it.
                let _ = handle.join();
            }
        }
    }
}

/// A worker's life: take jobs off the shared queue until it closes and
/// drains, running each (its panic is already caught by the job's slot
/// wrapper, so the worker survives it).
fn worker_loop(receiver: Arc<Mutex<mpsc::Receiver<Job>>>) {
    loop {
        let job = {
            let guard = match receiver.lock() {
                Ok(guard) => guard,
                Err(poisoned) => poisoned.into_inner(),
            };
            guard.recv()
        };
        match job {
            Ok(job) => job(),
            Err(_) => break,
        }
    }
}

/// One job's result slot: what the job returned, or the panic payload it
/// raised, written once by whoever ran the job.
type Slot<R> = Arc<Mutex<Option<Result<R, Box<dyn Any + Send>>>>>;

/// Store `value` in `slot`, surviving a poisoned lock (a panic while
/// holding it cannot happen — the store itself does not panic — but the
/// lock is taken the same way everywhere).
fn store<R>(slot: &Slot<R>, value: Result<R, Box<dyn Any + Send>>) {
    match slot.lock() {
        Ok(mut guard) => *guard = Some(value),
        Err(poisoned) => *poisoned.into_inner() = Some(value),
    }
}

/// Run `jobs` (one per run, in run order) on `pool` and collect what each
/// returned, in run order. Every job is wrapped so its panic lands in its
/// slot and its worker survives. The submitting thread then helps drain
/// the queue — running queued jobs itself — until every slot is filled:
/// a submitter nested inside a pool job therefore always has a thread to
/// run its jobs (its own), so nesting cannot exhaust the pool into a
/// deadlock. Only once all results are in does the first panic in run
/// order resume on this thread.
fn run_on_pool<R: Send + 'static>(
    pool: &Arc<Pool>,
    jobs: Vec<Box<dyn FnOnce() -> R + Send + 'static>>,
) -> Vec<R> {
    let slots: Vec<Slot<R>> = jobs.iter().map(|_| Arc::new(Mutex::new(None))).collect();
    let (done, finished) = mpsc::channel::<()>();
    for (job, slot) in jobs.into_iter().zip(slots.iter()) {
        let slot = Arc::clone(slot);
        let done = done.clone();
        pool.submit(Box::new(move || {
            let result = catch_unwind(AssertUnwindSafe(job));
            store(&slot, result);
            // The submitter waits for every job, so it is there to hear.
            let _ = done.send(());
        }));
    }
    drop(done);
    let mut left = slots.len();
    while left > 0 {
        // Help: run what is queued. A locked queue is an idle worker's,
        // which takes the next job itself.
        let queued = match pool.receiver.try_lock() {
            Ok(guard) => guard.try_recv().ok(),
            Err(std::sync::TryLockError::Poisoned(poisoned)) => {
                poisoned.into_inner().try_recv().ok()
            }
            Err(std::sync::TryLockError::WouldBlock) => None,
        };
        if let Some(job) = queued {
            job();
            continue;
        }
        // Nothing to help with: sleep until a job of this call ends. The
        // timeout looks at the queue again, for a nested call's sake.
        match finished.recv_timeout(Duration::from_millis(1)) {
            Ok(()) => left -= 1,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
            Err(mpsc::RecvTimeoutError::Disconnected) => break,
        }
    }
    let mut out: Vec<Option<R>> = Vec::with_capacity(slots.len());
    let mut first_panic: Option<Box<dyn Any + Send>> = None;
    for slot in &slots {
        let value = match slot.lock() {
            Ok(mut guard) => guard.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        match value {
            Some(Ok(result)) => out.push(Some(result)),
            Some(Err(payload)) => {
                if first_panic.is_none() {
                    first_panic = Some(payload);
                }
                out.push(None);
            }
            // A slot nobody filled: the queue closed under a queued job
            // (only possible if the pool was dropped mid-call, which the
            // caller's own `Threads` reference prevents). Raise it like a
            // panic in that run rather than inventing a sample.
            None => {
                if first_panic.is_none() {
                    first_panic =
                        Some(Box::new("the pool closed with a job unrun") as Box<dyn Any + Send>);
                }
                out.push(None);
            }
        }
    }
    if let Some(payload) = first_panic {
        std::panic::resume_unwind(payload);
    }
    let mut results = Vec::with_capacity(out.len());
    for result in out {
        match result {
            Some(result) => results.push(result),
            None => std::panic::resume_unwind(
                Box::new("the pool closed with a job unrun") as Box<dyn Any + Send>
            ),
        }
    }
    results
}

/// How many runs `units` of work become with `threads` threads.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn runs(units: usize, threads: usize) -> usize {
    runs_min(units, threads, MIN_UNITS_PER_RUN)
}

/// As [`runs`], with each run at least `min_units` long.
pub(crate) fn runs_min(units: usize, threads: usize, min_units: usize) -> usize {
    let threads = threads.max(1);
    let by_size = units.div_ceil(min_units.max(1)).max(1);
    threads.min(by_size)
}

/// The fewest rows of `width` samples worth a run of their own: as many as
/// hold the samples a pixel run needs. For row-shaped work, whose unit is a
/// whole row, as the `min_units` of the `_min` helpers.
pub(crate) fn min_rows(width: usize) -> usize {
    MIN_UNITS_PER_RUN.div_ceil(width.max(1))
}

/// `f` of every item, in the items' order, by `workers` threads (this one and
/// scoped ones), each taking the next item none has taken.
fn drained<I: Send, R: Send>(
    workers: usize,
    items: impl Iterator<Item = I> + Send,
    f: impl Fn(I) -> R + Sync,
) -> Vec<R> {
    let queue = Mutex::new(items.enumerate());
    let work = || {
        let next = || queue.lock().unwrap_or_else(|e| e.into_inner()).next();
        std::iter::from_fn(next)
            .map(|(i, item)| (i, f(item)))
            .collect::<Vec<_>>()
    };
    let mut done = std::thread::scope(|scope| {
        let others: Vec<_> = (1..workers).map(|_| scope.spawn(work)).collect();
        let mut done = work();
        for other in others {
            match other.join() {
                Ok(theirs) => done.extend(theirs),
                // A panic inside a run is a bug in this crate; carry it to the
                // caller's thread rather than swallowing it, so `catch_unwind`
                // around RAW decoding and the FFI boundary still see it.
                Err(payload) => std::panic::resume_unwind(payload),
            }
        }
        done
    });
    done.sort_unstable_by_key(|d| d.0);
    done.into_iter().map(|d| d.1).collect()
}

/// Run `f` over `data` cut into contiguous runs of whole units (`unit`
/// elements each — the channel count for pixels, the row stride for rows)
/// by `threads` scoped threads. `f` receives the index of the run's first
/// unit and the run itself. The [`Threads`] form is [`for_each_run_min`]
/// with [`MIN_UNITS_PER_RUN`] at `&threads`.
pub(crate) fn for_each_run<T, F>(data: &mut [T], unit: usize, threads: usize, f: F)
where
    T: Send + 'static,
    F: Fn(usize, &mut [T]) + Sync,
{
    let threads = Threads::Scoped(threads as u32);
    for_each_run_min(data, unit, MIN_UNITS_PER_RUN, &threads, f);
}

/// As [`for_each_run`], collecting what each run returns, in run order.
pub(crate) fn map_runs<T, R, F>(data: &mut [T], unit: usize, threads: usize, f: F) -> Vec<R>
where
    T: Send + 'static,
    R: Send + 'static,
    F: Fn(usize, &mut [T]) -> R + Sync,
{
    let threads = Threads::Scoped(threads as u32);
    map_runs_min(data, unit, MIN_UNITS_PER_RUN, &threads, f)
}

/// As [`for_each_run`], with each run at least `min_units` units long.
///
/// Scoped: `threads` threads take them one by one. Pool: the runs are
/// submitted to the caller's pool and this thread helps drain them, out
/// before the call returns — so no run's borrow outlives the call.
pub(crate) fn for_each_run_min<T, F>(
    data: &mut [T],
    unit: usize,
    min_units: usize,
    threads: &Threads,
    f: F,
) where
    T: Send + 'static,
    F: Fn(usize, &mut [T]) + Sync,
{
    let _: Vec<()> = map_runs_min(data, unit, min_units, threads, |first, run| f(first, run));
}

/// As [`map_runs`], with each run at least `min_units` units long, on
/// `threads` (see [`for_each_run_min`] for the two variants). Results are
/// in run order at any thread count; a panic in a run resumes on the
/// caller's thread (after every run was drained, on a pool).
pub(crate) fn map_runs_min<T, R, F>(
    data: &mut [T],
    unit: usize,
    min_units: usize,
    threads: &Threads,
    f: F,
) -> Vec<R>
where
    T: Send + 'static,
    R: Send + 'static,
    F: Fn(usize, &mut [T]) -> R + Sync,
{
    let unit = unit.max(1);
    let units = data.len() / unit;
    let workers = runs_min(units, threads.workers(), min_units);
    if workers <= 1 {
        return vec![f(0, data)];
    }
    let per = units.div_ceil(runs_min(units, workers * RUNS_PER_THREAD, min_units));
    match threads {
        Threads::Scoped(_) => drained(
            workers,
            data.chunks_mut(per * unit).enumerate(),
            |(i, run)| f(i * per, run),
        ),
        Threads::Pool(pool) => {
            // SAFETY: the jobs borrow `f` and one disjoint chunk of `data`
            // each (from `chunks_mut`). The erased `'static` lifetimes last
            // only because `run_on_pool` does not return until every job's
            // result slot is filled — every job has run to completion (or
            // to its caught panic) — and this thread helps drain the queue
            // itself, so completion does not depend on a free worker. Both
            // borrows therefore end before `data` or `f` go out of scope.
            let f_ref: &'static (dyn Fn(usize, &mut [T]) -> R + Sync) =
                unsafe { std::mem::transmute(&f as &(dyn Fn(usize, &mut [T]) -> R + Sync)) };
            let jobs: Vec<Box<dyn FnOnce() -> R + Send + 'static>> = data
                .chunks_mut(per * unit)
                .enumerate()
                .map(|(i, run)| {
                    let run: &'static mut [T] = unsafe { std::mem::transmute(run) };
                    Box::new(move || f_ref(i * per, run)) as Box<dyn FnOnce() -> R + Send + 'static>
                })
                .collect();
            run_on_pool(pool, jobs)
        }
    }
}

/// Read-only runs over `units` indices on `threads` scoped threads:
/// `f(first, count)` for each run, in run order. For work that reads a
/// shared buffer and writes somewhere else (a histogram per run, merged
/// afterwards). The [`Threads`] form is [`map_ranges_min`] with
/// [`MIN_UNITS_PER_RUN`] at `&threads`.
#[allow(dead_code)] // the spatial op executors reach for it
pub(crate) fn map_ranges<R, F>(units: usize, threads: usize, f: F) -> Vec<R>
where
    R: Send + 'static,
    F: Fn(usize, usize) -> R + Sync,
{
    let threads = Threads::Scoped(threads as u32);
    map_ranges_min(units, MIN_UNITS_PER_RUN, &threads, f)
}

/// As [`map_ranges`], with each run at least `min_units` long, on `threads`
/// (see [`for_each_run_min`] for the two variants).
pub(crate) fn map_ranges_min<R, F>(
    units: usize,
    min_units: usize,
    threads: &Threads,
    f: F,
) -> Vec<R>
where
    R: Send + 'static,
    F: Fn(usize, usize) -> R + Sync,
{
    let workers = runs_min(units, threads.workers(), min_units);
    if workers <= 1 {
        return vec![f(0, units)];
    }
    let per = units.div_ceil(runs_min(units, workers * RUNS_PER_THREAD, min_units));
    // `per` may divide more coarsely than asked (10 units in 8 runs of
    // at least 1 is 5 runs of 2): only the runs that hold work, so
    // every run is non-empty. A caller may still slice at `count == 0`
    // only in the single-run path above (empty `units`).
    let n = units.div_ceil(per);
    match threads {
        Threads::Scoped(_) => drained(workers, 0..n, |i| {
            let first = i * per;
            f(first, per.min(units - first))
        }),
        Threads::Pool(pool) => {
            // SAFETY: the jobs borrow `f` for the call. The erased
            // `'static` lifetime lasts only because `run_on_pool` does not
            // return until every job's result slot is filled — every job
            // has run to completion (or to its caught panic) — and this
            // thread helps drain the queue itself, so completion does not
            // depend on a free worker. The borrow therefore ends before
            // `f` goes out of scope.
            let f_ref: &'static (dyn Fn(usize, usize) -> R + Sync) =
                unsafe { std::mem::transmute(&f as &(dyn Fn(usize, usize) -> R + Sync)) };
            let jobs: Vec<Box<dyn FnOnce() -> R + Send + 'static>> = (0..n)
                .map(|i| {
                    let first = i * per;
                    let count = per.min(units - first);
                    Box::new(move || f_ref(first, count)) as Box<dyn FnOnce() -> R + Send + 'static>
                })
                .collect();
            run_on_pool(pool, jobs)
        }
    }
}

/// `f` of every item, in the items' order: as many runs as `work` units make
/// at least `min_units` long each, on `threads`, every run taking the next item
/// none has taken, so that uneven items even out. `f` is given its run's own
/// scratch and the threads it may use for itself: all of them where there is
/// one run.
pub(crate) fn map_shared<T, S, R>(
    items: &[T],
    work: usize,
    min_units: usize,
    threads: &Threads,
    f: impl Fn(&T, &mut S, usize) -> R + Sync,
) -> Vec<R>
where
    T: Sync,
    S: Default,
    R: Send + 'static,
{
    let runs = runs_min(work, threads.workers(), min_units).min(items.len());
    let within = if runs > 1 { 1 } else { threads.workers() };
    let next = AtomicUsize::new(0);
    let done = map_ranges_min(runs, 1, threads, |_, _| {
        let mut scratch = S::default();
        std::iter::from_fn(|| {
            let at = next.fetch_add(1, Ordering::Relaxed);
            items
                .get(at)
                .map(|item| (at, f(item, &mut scratch, within)))
        })
        .collect::<Vec<_>>()
    });
    let mut done: Vec<(usize, R)> = done.into_iter().flatten().collect();
    done.sort_unstable_by_key(|d| d.0);
    done.into_iter().map(|d| d.1).collect()
}

/// How often a waiting [`Team`] thread looks again before it parks.
const SPINS: u32 = 1 << 11;

/// Wait for `ready`: spin briefly, then park. Whoever makes it ready unparks
/// this thread afterwards.
fn wait_until(ready: impl Fn() -> bool) {
    for _ in 0..SPINS {
        if ready() {
            return;
        }
        std::hint::spin_loop();
    }
    while !ready() {
        std::thread::park();
    }
}

/// A pass's work, called with the member's number.
type Share<'a> = &'a (dyn Fn(usize) + Sync + 'a);

/// What a [`Team`]'s lead and its workers both see.
struct Muster {
    /// The number of the pass last posted.
    pass: AtomicUsize,
    /// That pass's work, on the lead's stack while the pass runs.
    share: AtomicPtr<Share<'static>>,
    /// Workers still in the pass.
    busy: AtomicUsize,
    /// No further pass will be posted.
    over: AtomicBool,
    /// What a worker's share panicked with.
    panic: Mutex<Option<Box<dyn Any + Send>>>,
}

/// A worker's life: each pass posted, until the team is over.
fn serve(muster: &Muster, member: usize, lead: Thread) {
    let mut seen = 0;
    loop {
        wait_until(|| {
            muster.pass.load(Ordering::Acquire) != seen || muster.over.load(Ordering::Acquire)
        });
        if muster.over.load(Ordering::Acquire) {
            return;
        }
        seen = muster.pass.load(Ordering::Acquire);
        // SAFETY: the pointer was stored before `pass` was raised, and the
        // lead keeps what it points at, and everything that borrows, alive
        // until `busy` is 0, which is after this share has returned.
        let share = unsafe { *muster.share.load(Ordering::Acquire) };
        if let Err(payload) = catch_unwind(AssertUnwindSafe(|| share(member))) {
            match muster.panic.lock() {
                Ok(mut first) => *first = Some(payload),
                Err(poisoned) => *poisoned.into_inner() = Some(payload),
            }
        }
        if muster.busy.fetch_sub(1, Ordering::AcqRel) == 1 {
            lead.unpark();
        }
    }
}

/// Holds the lead in a pass until every worker has left it, on return and
/// through a panic alike.
struct Settle<'a>(&'a AtomicUsize);

impl Drop for Settle<'_> {
    fn drop(&mut self) {
        wait_until(|| self.0.load(Ordering::Acquire) == 0);
    }
}

/// Scoped workers kept for many short passes over borrowed data, for work
/// that would otherwise start threads at every pass. The thread that made
/// the team leads: it posts each pass, takes the first share and returns
/// when all are done. Made by [`with_team`].
pub(crate) struct Team<'a> {
    muster: &'a Muster,
    workers: Vec<Thread>,
    /// The lead is the thread the workers wake: the team never leaves it.
    stays: PhantomData<*const ()>,
}

impl Team<'_> {
    /// Cut `data` into a run a member, each at least `min_units` long, call
    /// `f(first, run)` on each, and give the largest of what they returned
    /// (none below 0). One run is the lead's alone and wakes nobody. A
    /// panic in any run resumes on the lead once all are done.
    pub(crate) fn max_over<T: Send>(
        &mut self,
        data: &mut [T],
        min_units: usize,
        f: impl Fn(usize, &mut [T]) -> f64 + Sync,
    ) -> f64 {
        let units = data.len();
        let runs = runs_min(units, self.workers.len() + 1, min_units);
        if runs <= 1 {
            return f(0, data);
        }
        let per = units.div_ceil(runs);
        let base = AtomicPtr::new(data.as_mut_ptr());
        // The bits of 0.0; of numbers none below 0, the larger has the
        // larger bits.
        let worst = AtomicU64::new(0);
        self.post(&|member| {
            let first = member * per;
            if first >= units {
                return;
            }
            // SAFETY: `first..first + len` lies in `data`, no two members
            // share an index, and `data` stays mutably borrowed until
            // `post` returns, after every member has finished.
            let run = unsafe {
                std::slice::from_raw_parts_mut(
                    base.load(Ordering::Relaxed).add(first),
                    per.min(units - first),
                )
            };
            worst.fetch_max(f(first, run).to_bits(), Ordering::Relaxed);
        });
        f64::from_bits(worst.load(Ordering::Relaxed))
    }

    /// One pass: `share` on every member, this thread as member 0.
    fn post(&mut self, share: Share<'_>) {
        let muster = self.muster;
        muster.share.store(
            std::ptr::from_ref(&share)
                .cast::<Share<'static>>()
                .cast_mut(),
            Ordering::Release,
        );
        muster.busy.store(self.workers.len(), Ordering::Release);
        muster.pass.fetch_add(1, Ordering::Release);
        for worker in &self.workers {
            worker.unpark();
        }
        let settle = Settle(&muster.busy);
        share(0);
        drop(settle);
        let panic = match muster.panic.lock() {
            Ok(mut first) => first.take(),
            Err(poisoned) => poisoned.into_inner().take(),
        };
        if let Some(payload) = panic {
            std::panic::resume_unwind(payload);
        }
    }
}

impl Drop for Team<'_> {
    /// Let every worker go, so the scope can join them.
    fn drop(&mut self) {
        self.muster.over.store(true, Ordering::Release);
        for worker in &self.workers {
            worker.unpark();
        }
    }
}

/// Lead `f` with a [`Team`] of `members` threads (this one and `members − 1`
/// scoped ones, joined before the call returns). Never a caller's [`Pool`]:
/// a worker here waits between passes, which a pool's job must not.
pub(crate) fn with_team<R>(members: usize, f: impl FnOnce(&mut Team) -> R) -> R {
    let muster = Muster {
        pass: AtomicUsize::new(0),
        share: AtomicPtr::new(std::ptr::null_mut()),
        busy: AtomicUsize::new(0),
        over: AtomicBool::new(false),
        panic: Mutex::new(None),
    };
    std::thread::scope(|scope| {
        let muster = &muster;
        // Dropped on the way out, also through a panic of a later spawn.
        let mut team = Team {
            muster,
            workers: Vec::new(),
            stays: PhantomData,
        };
        for member in 1..members {
            let lead = std::thread::current();
            let worker = scope.spawn(move || serve(muster, member, lead));
            team.workers.push(worker.thread().clone());
        }
        f(&mut team)
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One of each executor at each size the tests use: the table every
    /// test below runs under, so scoped and pooled are held to the same
    /// bytes. Pools are dropped (joined) at each table's end.
    fn executors() -> Vec<(Threads, usize)> {
        let mut table: Vec<(Threads, usize)> = Vec::new();
        for n in [1u32, 2, 3, 7, 8, 64] {
            table.push((Threads::Scoped(n), n as usize));
        }
        for n in [1u32, 3, 8] {
            let pool = Pool::new(n).unwrap();
            table.push((Threads::Pool(pool), n as usize));
        }
        table
    }

    #[test]
    fn every_unit_is_visited_once_and_in_place() {
        for (threads, _) in executors() {
            let mut data: Vec<u32> = vec![0; 3 * 50_000];
            for_each_run_min(&mut data, 3, MIN_UNITS_PER_RUN, &threads, |first, run| {
                for (i, px) in run.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                    px[0] = (first + i) as u32;
                    px[1] += 1;
                }
            });
            for (i, px) in data.as_chunks::<3>().0.iter().enumerate() {
                assert_eq!(px[0], i as u32);
                assert_eq!(px[1], 1);
            }
        }
    }

    #[test]
    fn ranges_cover_every_index_in_order() {
        for (threads, _) in executors() {
            let spans = map_ranges_min(100_003, MIN_UNITS_PER_RUN, &threads, |first, count| {
                (first, count)
            });
            let mut next = 0;
            for (first, count) in spans {
                assert_eq!(first, next);
                next += count;
            }
            assert_eq!(next, 100_003);
        }
    }

    /// The submitting thread sleeps while its runs are elsewhere: it does
    /// not spend the wait on a core. `schedstat`'s first field is this
    /// thread's time on a CPU, in nanoseconds.
    #[cfg(target_os = "linux")]
    #[test]
    fn a_pool_submitter_does_not_spin_while_it_waits() {
        fn on_cpu() -> u64 {
            let stat = std::fs::read_to_string("/proc/thread-self/schedstat").unwrap();
            stat.split_whitespace().next().unwrap().parse().unwrap()
        }
        let pool = Threads::Pool(Pool::new(8).unwrap());
        // Let the idle workers reach the queue.
        std::thread::sleep(Duration::from_millis(50));
        let before = on_cpu();
        map_ranges_min(2, 1, &pool, |_, _| {
            std::thread::sleep(Duration::from_millis(500))
        });
        let spent = Duration::from_nanos(on_cpu() - before);
        assert!(spent < Duration::from_millis(150), "{spent:?}");
    }

    #[test]
    fn a_tiny_buffer_is_one_run() {
        assert_eq!(runs(10, 16), 1);
        assert_eq!(runs(MIN_UNITS_PER_RUN * 3, 16), 3);
        for (threads, _) in executors() {
            let mut data = vec![0u32; 10];
            let runs_seen = map_runs_min(&mut data, 1, MIN_UNITS_PER_RUN, &threads, |_, run| {
                run.len()
            });
            assert_eq!(runs_seen, vec![10]);
        }
    }

    #[test]
    fn rows_are_cut_by_the_samples_they_hold() {
        assert_eq!(min_rows(2048), 2);
        assert_eq!(min_rows(1), MIN_UNITS_PER_RUN);
        for (threads, _) in executors() {
            let mut rows = vec![0u8; 2048 * 1000];
            let spans = map_runs_min(&mut rows, 2048, min_rows(2048), &threads, |first, run| {
                (first, run.len() / 2048)
            });
            assert_eq!(spans.iter().map(|s| s.1).sum::<usize>(), 1000);
            assert!(spans.iter().all(|s| s.1 > 0));
            let runs = |units: usize| match threads.workers() {
                0 | 1 => 1,
                n => (n * RUNS_PER_THREAD).min(units),
            };
            assert!(spans.len() <= runs(500));
            let ranges = map_ranges_min(10, 1, &threads, |first, count| (first, count));
            let per = 10usize.div_ceil(runs(10));
            assert_eq!(ranges.len(), 10usize.div_ceil(per));
        }
    }

    #[test]
    fn no_run_is_empty_when_the_work_divides_coarsely() {
        // 10 units, 8 threads, at least 1 unit a run: `per` is 2, so five
        // runs hold the work; runs 6–8 would have been empty (and a caller
        // handing one to a codec-sized zero dimension failed outright).
        for n in [6u32, 8, 64] {
            let scoped = Threads::Scoped(n);
            let spans = map_ranges_min(10, 1, &scoped, |first, count| (first, count));
            assert_coarse_spans(&spans, n);
            let pool = Threads::Pool(Pool::new(n.min(8)).unwrap());
            let spans = map_ranges_min(10, 1, &pool, |first, count| (first, count));
            assert_coarse_spans(&spans, n);
        }
    }

    fn assert_coarse_spans(spans: &[(usize, usize)], threads: u32) {
        let mut next = 0;
        for (first, count) in spans {
            assert_eq!(*first, next);
            assert!(*count > 0, "empty run at {first} for {threads} threads");
            next += count;
        }
        assert_eq!(next, 10);
    }

    #[test]
    fn the_usize_wrappers_agree_with_the_threads_cores() {
        let mut by_wrapper = vec![0u32; 3 * 50_000];
        for_each_run(&mut by_wrapper, 3, 4, |first, run| {
            for (i, px) in run.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                px[0] = (first + i) as u32;
                px[2] = 7;
            }
        });
        let mut by_core = by_wrapper.clone();
        by_core.fill(0);
        let pool = Threads::Pool(Pool::new(4).unwrap());
        for_each_run_min(&mut by_core, 3, MIN_UNITS_PER_RUN, &pool, |first, run| {
            for (i, px) in run.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                px[0] = (first + i) as u32;
                px[2] = 7;
            }
        });
        assert_eq!(by_wrapper, by_core);
        let ranges = map_ranges(100_003, 4, |first, count| (first, count));
        let pooled = map_ranges_min(100_003, MIN_UNITS_PER_RUN, &pool, |first, count| {
            (first, count)
        });
        assert_eq!(ranges.iter().map(|s| s.1).sum::<usize>(), 100_003);
        assert_eq!(pooled.iter().map(|s| s.1).sum::<usize>(), 100_003);
    }

    #[test]
    fn a_pool_refuses_a_worker_count_outside_1_to_1024_by_threads() {
        for n in [0u32, 1025, u32::MAX] {
            let e = Pool::new(n).unwrap_err();
            assert!(
                matches!(&e, PixlError::InvalidRequest { field, .. } if field == "threads"),
                "{e}"
            );
            let e = Threads::Scoped(n).validate("threads").unwrap_err();
            assert!(
                matches!(&e, PixlError::InvalidRequest { field, .. } if field == "threads"),
                "{e}"
            );
        }
        assert!(Threads::Scoped(1024).validate("threads").is_ok());
        assert_eq!(Threads::Scoped(7).workers(), 7);
    }

    #[test]
    fn a_pool_is_reused_and_survives_a_panicking_run() {
        let pool = Threads::Pool(Pool::new(4).unwrap());
        // A run panics: the panic resumes here, in run order, and the
        // workers survive it.
        let mut data = vec![0u32; 100_000];
        let panicked = std::panic::catch_unwind(AssertUnwindSafe(|| {
            let _ = map_runs_min(&mut data, 1, 1, &pool, |first, run| {
                if first == 0 {
                    panic!("a run makes no samples");
                }
                run.len()
            });
        }));
        assert!(panicked.is_err());
        // The same pool runs the next call whole: every unit once, in place.
        let mut data = vec![0u32; 3 * 50_000];
        for_each_run_min(&mut data, 3, MIN_UNITS_PER_RUN, &pool, |first, run| {
            for (i, px) in run.as_chunks_mut::<3>().0.iter_mut().enumerate() {
                px[0] = (first + i) as u32;
            }
        });
        for (i, px) in data.as_chunks::<3>().0.iter().enumerate() {
            assert_eq!(px[0], i as u32);
        }
        // And a second render-sized call on the same pool agrees with a
        // scoped one, run for run.
        let spans = map_ranges_min(100_003, 1, &pool, |first, count| (first, count));
        let mut next = 0;
        for (first, count) in spans {
            assert_eq!(first, next);
            assert!(count > 0);
            next += count;
        }
        assert_eq!(next, 100_003);
    }

    #[test]
    fn dropping_a_pool_joins_its_workers() {
        let pool = Pool::new(3).unwrap();
        let threads = Threads::Pool(Arc::clone(&pool));
        let mut data = vec![0u32; 50_000];
        map_runs_min(&mut data, 1, MIN_UNITS_PER_RUN, &threads, |_, run| {
            run.len()
        });
        drop(threads);
        // The last drop closes the queue and joins the workers; reaching
        // here at all is the assertion (a hang would stall the suite).
        drop(pool);
    }

    #[test]
    fn a_team_runs_every_index_once_a_pass_and_survives_a_panic() {
        // The lead's share panics, then a worker's.
        for panics_at in [0usize, 75] {
            let mut data = vec![0u32; 100];
            let caught = catch_unwind(AssertUnwindSafe(|| {
                with_team(4, |team| {
                    for _ in 0..200 {
                        let most = team.max_over(&mut data, 1, |first, run| {
                            for v in run.iter_mut() {
                                *v += 1;
                            }
                            (first + run.len()) as f64
                        });
                        assert_eq!(most, 100.0);
                    }
                    team.max_over(&mut data, 1, |first, _| {
                        assert!(first != panics_at, "as asked");
                        0.0
                    });
                })
            }));
            assert!(caught.is_err(), "share at {panics_at}");
            assert!(data.iter().all(|&v| v == 200), "share at {panics_at}");
        }
    }
}
