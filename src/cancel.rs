//! Cancelling a call in flight.
//!
//! When to cancel is the caller's decision — a host drops a stale preview
//! because a slider moved, PIXL cannot know that. The engine only gives the
//! caller a flag to set and looks at it: at every stage boundary, between the
//! operations of a grade, between the iterations of a reconstruction and the
//! tiles of a model, and between the row blocks of a measurement. A check
//! never touches a sample, so a call that is not cancelled produces exactly
//! the bytes it would have produced without a token, at any thread count.
//!
//! Two things are stopped from inside: a running model (every model tile and
//! every model call goes through `ai::runtime::run_until_cancelled`, which
//! raises ONNX Runtime's terminate flag; the runtime reads it between graph
//! nodes, so a provider that runs the graph as one node finishes it first),
//! and LibRaw's `unpack` (the shim raises LibRaw's own cancel flag, which its
//! decoders read between rows; a decoder that never reads it — CR3's and
//! Fuji's compressed ones — runs to its end). Nothing inside a codec is
//! interrupted: libjpeg-turbo, libjxl, libheif and libwebp run their call to
//! the end, and so does a single grade operation, and a model session's
//! build (ONNX Runtime has no way to stop one: see `ModelSession::load`). A
//! cancel is noticed at the next check after it is set.
//!
//! A cancelled call returns [`PixlError::Cancelled`] naming the stage it
//! stopped in, and never a partial result: the sink is written last, after
//! the final check, so nothing is left at a `Sink::Path` and `Sink::Bytes`
//! returns no bytes. The call returns only once its work has stopped — no
//! thread of it runs on — so the error *is* the acknowledgement that the
//! engine has let go: a host's scheduler can await it before starting the
//! next call (the Node binding's promise rejects at that moment, not when
//! the signal aborts).
//!
//! **Progress** (pull-only). The token also counts: where the engine already
//! loops over steps it lays out in advance — the windows of a model's tiled
//! run, a RAW develop's bands — it adds the steps it is about to take to the
//! token's `total` before the first, and one to `done` after each. The caller
//! reads [`CancelToken::progress`] when and as often as it likes, from any
//! thread; nothing is pushed, no callback crosses a thread, and a read never
//! changes a sample. `total` grows as the call reaches each stage that loops
//! (a learned demosaic plans its whole frame's windows at once, an enhance
//! chain all its steps' windows at once), so `done ≤ total` at every read
//! but `done / total` can step back when a later stage is laid out.

use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use crate::error::PixlError;

/// A flag the caller hands to `convert` or `analyze` (`cancel` on the
/// request) and may set from any thread while the call runs.
///
/// A token only ever goes from not cancelled to cancelled: one cancelled
/// before the call starts stops it at the first check, and one that is
/// reused after a cancel stops every call it is given. Make a new token for
/// each call. It carries no state between calls beyond its own flag and its
/// two counters (which a reused token keeps adding to), and the engine keeps
/// none: nothing is registered anywhere.
#[derive(Debug)]
pub struct CancelToken {
    cancelled: AtomicBool,
    /// Steps finished (see [`CancelToken::progress`]).
    done: AtomicU64,
    /// Steps laid out so far.
    total: AtomicU64,
}

/// What a call holding a token has counted so far: `done` of the `total`
/// steps it has laid out ([`CancelToken::progress`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct Progress {
    /// Steps finished: graph nodes, model windows run, bands developed.
    pub done: u64,
    /// Steps laid out so far; grows as the call reaches each stage that
    /// loops. Never less than `done`.
    pub total: u64,
}

impl CancelToken {
    /// A token that is not cancelled, its counters at 0.
    pub fn new() -> Arc<Self> {
        Arc::new(CancelToken {
            cancelled: AtomicBool::new(false),
            done: AtomicU64::new(0),
            total: AtomicU64::new(0),
        })
    }

    /// What the calls holding this token have counted so far. Safe from any
    /// thread while they run; `done ≤ total` at every read. What is counted:
    /// each node of a graph render (`convert` and `render`), each window of a
    /// model's tiled run (an enhance step, an AI upscale, a RAW denoiser, a
    /// learned demosaic) and each band of a RAW develop. A call that lays out
    /// no such loop counts nothing (`0 / 0`): a host shows its own
    /// indeterminate state then. Counting never changes a sample, at any
    /// thread count.
    pub fn progress(&self) -> Progress {
        // `done` first: a step adds to `total` (Release) before it adds to
        // `done` (Release), so a `total` read after an Acquire of `done`
        // holds every step that `done` counts.
        let done = self.done.load(Ordering::Acquire);
        let total = self.total.load(Ordering::Acquire);
        // `max` holds the promise for a step a caller took without planning
        // it (none does: `step` debug-asserts it, and the tests hold that
        // `done` reaches `total` exactly).
        Progress {
            done,
            total: total.max(done),
        }
    }

    /// Ask every call holding this token to stop at its next check. Safe from
    /// any thread, any number of times.
    pub fn cancel(&self) {
        // Relaxed: the flag orders nothing else, and a check that reads it a
        // moment late only means one more step of work.
        self.cancelled.store(true, Ordering::Relaxed);
    }

    /// Whether `cancel` has been called.
    pub fn is_cancelled(&self) -> bool {
        self.cancelled.load(Ordering::Relaxed)
    }
}

/// Two tokens are equal only when they are the same token: a request compares
/// equal to itself, never to one holding a different flag.
impl PartialEq for CancelToken {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

/// The view of a request's token that the pipeline's stages carry: cheap to
/// copy, and a no-op when the request has none. The public executors that
/// take one (`color::grade_run::run`, `color::apply::Work`) are given
/// [`Cancel::NONE`] by a caller with nothing to cancel.
#[derive(Debug, Clone, Copy)]
pub struct Cancel<'a> {
    token: Option<&'a Arc<CancelToken>>,
    counts: Counts,
}

/// What a view of a token counts into its progress. (Only the model path
/// plans ahead or runs quiet, so without `enhance` only `Plans` is made.)
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Counts {
    /// Plans its loops' steps and counts them.
    Plans,
    /// Counts its steps, which a caller further up has already planned.
    Steps,
    /// Nothing: work inside a step another loop counts.
    Nothing,
}

impl<'a> Cancel<'a> {
    /// No token: every check passes.
    pub const NONE: Cancel<'static> = Cancel {
        token: None,
        counts: Counts::Plans,
    };

    /// A view of the request's token, or of nothing when it has none.
    pub fn of(token: Option<&'a Arc<CancelToken>>) -> Self {
        Cancel {
            token,
            counts: Counts::Plans,
        }
    }

    /// The token itself, for work that hands it on (a `Subgraph`'s inner
    /// render shares the outer call's flag and counters).
    pub fn token(&self) -> Option<Arc<CancelToken>> {
        self.token.cloned()
    }

    /// Whether the caller has asked the call to stop. One relaxed load.
    #[inline]
    pub fn requested(self) -> bool {
        self.token.is_some_and(|t| t.is_cancelled())
    }

    /// Whether the request carries a token at all: work that can only be
    /// stopped by watching it (a model run, LibRaw's unpack) watches only
    /// then.
    #[inline]
    pub fn watched(self) -> bool {
        self.token.is_some()
    }

    /// Add `steps` to the token's total: the steps a loop is about to take,
    /// before its first. A no-op without a token, and on a
    /// [`planned`](Self::planned) view.
    #[inline]
    pub(crate) fn plan(self, steps: u64) {
        if let (Some(t), Counts::Plans) = (self.token, self.counts) {
            t.total.fetch_add(steps, Ordering::Release);
        }
    }

    /// One planned step finished. A no-op without a token, and on a
    /// [`quiet`](Self::quiet) view.
    #[inline]
    pub(crate) fn step(self) {
        if let (Some(t), Counts::Plans | Counts::Steps) = (self.token, self.counts) {
            let _done = t.done.fetch_add(1, Ordering::Release) + 1;
            // Every step is planned before it is taken, so a mis-planned
            // loop (a step its plan left out) fails here in a debug build,
            // not hidden by `progress`'s `max`.
            debug_assert!(
                _done <= t.total.load(Ordering::Acquire),
                "a step the token's plan left out ({_done} done)"
            );
        }
    }

    /// This view for work whose steps the caller has already added to the
    /// total: its [`plan`](Self::plan) adds nothing, its steps still count.
    #[inline]
    pub(crate) fn planned(self) -> Self {
        Cancel {
            token: self.token,
            counts: match self.counts {
                Counts::Nothing => Counts::Nothing,
                Counts::Plans | Counts::Steps => Counts::Steps,
            },
        }
    }

    /// This view for work inside a step another loop counts (the mosaic
    /// rows a learned demosaic's band reads): it checks the token as ever
    /// and counts nothing.
    #[inline]
    pub(crate) fn quiet(self) -> Self {
        Cancel {
            token: self.token,
            counts: Counts::Nothing,
        }
    }

    /// `Err(Cancelled { stage })` once the caller has asked the call to stop.
    #[inline]
    pub fn check(self, stage: &str) -> Result<(), PixlError> {
        if self.requested() {
            Err(PixlError::Cancelled {
                stage: stage.to_string(),
            })
        } else {
            Ok(())
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_compare_by_identity() {
        let a = CancelToken::new();
        let b = CancelToken::new();
        assert_eq!(a, a.clone());
        assert_ne!(a, b);
    }

    #[test]
    fn progress_counts_planned_steps() {
        let t = CancelToken::new();
        assert_eq!(t.progress(), Progress { done: 0, total: 0 });
        let c = Cancel::of(Some(&t));
        c.plan(3);
        c.step();
        assert_eq!(t.progress(), Progress { done: 1, total: 3 });
        // A planned view counts its steps and adds nothing to the total.
        let p = c.planned();
        p.plan(10);
        p.step();
        assert_eq!(t.progress(), Progress { done: 2, total: 3 });
        // A quiet view counts nothing, and still stops.
        let q = c.quiet();
        q.plan(4);
        q.step();
        q.planned().step();
        assert_eq!(t.progress(), Progress { done: 2, total: 3 });
        // Without a token nothing is counted, and nothing fails.
        Cancel::NONE.plan(5);
        Cancel::NONE.step();
        // Counting never cancels.
        assert!(!t.is_cancelled());
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic(expected = "a step the token's plan left out")]
    fn a_step_its_plan_left_out_fails_a_debug_build() {
        let t = CancelToken::new();
        let c = Cancel::of(Some(&t));
        c.plan(1);
        c.step();
        c.step();
    }

    #[test]
    fn progress_is_never_ahead_of_its_total_across_threads() {
        let t = CancelToken::new();
        std::thread::scope(|s| {
            let worker = s.spawn(|| {
                let c = Cancel::of(Some(&t));
                for _ in 0..2_000 {
                    c.plan(2);
                    c.step();
                    c.step();
                }
            });
            let mut last = 0;
            while !worker.is_finished() {
                let p = t.progress();
                assert!(p.done <= p.total);
                assert!(p.done >= last, "done went back");
                last = p.done;
            }
        });
        assert_eq!(
            t.progress(),
            Progress {
                done: 4_000,
                total: 4_000
            }
        );
    }
}
