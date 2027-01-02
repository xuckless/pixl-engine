//! Simulations: `Particles`, `Cloth` and `Fluid`, each a node that answers a
//! `Scene` for the time asked.
//!
//! A simulation is its first state and a step of a stated length. The state
//! at a time is that of the last step at or before it, computed from the
//! first; nothing depends on which times were asked before. Given a
//! [`RenderCache`](crate::graph::RenderCache), a run keeps its last state and
//! every `keep_every`th there, and the next one starts from the nearest it
//! finds: playing forward costs a step a frame. The states are found by a key
//! over the node's parameters and every pose it read up to them, so an edit
//! finds none of the old run's.
//!
//! The parameters are those at the time rendered, for the whole run: a curve
//! on one of them is another simulation at every frame. What moves is the
//! `transform` port, read at every step.

pub mod cloth;
pub mod fluid;
pub mod forces;
pub mod particles;

use std::sync::Arc;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::transform3::IDENTITY;
use crate::error::PixlError;
use crate::graph::{EvalCx, Inputs, NodeKey, Value, Written};
use crate::time::{Rational, Time, scaled};

/// The most steps a run may take.
const MAX_STEPS: u64 = 100_000;

/// When a simulation starts and how it advances.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SimClock {
    /// The time of the first state; before it that state stands still.
    pub start: Time,
    /// Seconds a step advances, above 0. Smaller is more exact and slower;
    /// another step is another picture.
    pub step: Time,
    /// Keep every this many steps' state in the render's cache, at least 1:
    /// going back in time starts from the nearest one kept.
    pub keep_every: u32,
}

impl SimClock {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        self.start.validate(&format!("{field}.start"))?;
        self.step.validate(&format!("{field}.step"))?;
        if self.step <= Time::ZERO {
            return Err(PixlError::invalid(
                &format!("{field}.step"),
                "must be above 0",
            ));
        }
        if self.keep_every == 0 {
            return Err(PixlError::invalid(
                &format!("{field}.keep_every"),
                "must be at least 1",
            ));
        }
        Ok(())
    }

    /// Whole steps from the start to `at`.
    fn steps(&self, at: Time) -> u64 {
        let (n, d) = ((at - self.start).to_rational() / self.step.to_rational()).wide();
        u64::try_from(n.div_euclid(d.max(1))).unwrap_or(0)
    }

    /// The times of the first state and of every step to `at`; no more of
    /// them than a run may take ([`run`] refuses the rest).
    fn times(&self, at: Time) -> Vec<Time> {
        (0..=self.steps(at).min(MAX_STEPS))
            .map(|k| self.start + scaled(self.step, Rational::raw(k as i64, 1)))
            .collect()
    }

    /// Seconds a step.
    fn seconds(&self) -> f64 {
        self.step.to_f64()
    }
}

/// One step's surroundings.
struct Step<'a> {
    /// Seconds.
    dt: f64,
    /// Seconds from the start to this step's end.
    time: f64,
    /// Which step this is, from 1.
    number: u64,
    /// The `transform` port before and after it.
    pose: [[f64; 16]; 2],
    threads: &'a crate::par::Threads,
}

/// A simulation as [`run`] drives it.
trait Simulation: Serialize {
    type State: Clone + Send + Sync + 'static;

    /// The state before the first step.
    fn first(&self, pose: &[f64; 16]) -> Self::State;

    fn step(&self, state: &mut Self::State, step: &Step);

    /// Bytes `state` holds, for the cache's budget.
    fn bytes(state: &Self::State) -> usize;
}

/// The poses on the `transform` port, one a step; none when it has no edge.
fn poses(inputs: &Inputs, port: usize) -> Vec<[f64; 16]> {
    inputs
        .many(port)
        .filter_map(|v| match v {
            Value::Transform(m) => Some(*m),
            _ => None,
        })
        .collect()
}

/// `sim`'s state at the render's time.
fn run<S: Simulation>(
    sim: &S,
    name: &str,
    clock: &SimClock,
    poses: &[[f64; 16]],
    cx: &EvalCx,
) -> Result<Arc<S::State>, PixlError> {
    let steps = clock.steps(cx.plan.at);
    if steps > MAX_STEPS {
        return Err(PixlError::invalid(
            "clock.step",
            format!("{steps} steps to this time; at most {MAX_STEPS}"),
        ));
    }
    let steps = steps as usize;
    let pose = |k: usize| poses.get(k).copied().unwrap_or(IDENTITY);
    let payload = Written::of(sim)
        .map_err(|e| PixlError::invariant(&cx.field, e))?
        .digest;
    // Each step's key: everything its state came from.
    let mut keys: Vec<NodeKey> = Vec::with_capacity(steps + 1);
    for k in 0..=steps {
        let mut h = Sha256::new();
        match keys.last() {
            Some(before) => h.update(before.0),
            None => {
                h.update(b"simulation");
                h.update(name.as_bytes());
                h.update(&payload);
            }
        }
        for v in pose(k) {
            h.update(v.to_le_bytes());
        }
        keys.push(NodeKey(h.finalize().into()));
    }
    let kept = cx.cache.and_then(|cache| {
        keys.iter().enumerate().rev().find_map(|(k, key)| {
            let state = cache.state(key)?.downcast::<S::State>().ok()?;
            Some((k, state))
        })
    });
    let (from, start) = kept.unwrap_or_else(|| (0, Arc::new(sim.first(&pose(0)))));
    if from == steps {
        return Ok(start);
    }
    let mut state = (*start).clone();
    for (k, key) in keys.iter().enumerate().skip(from + 1) {
        cx.cancel.check(&cx.field)?;
        sim.step(
            &mut state,
            &Step {
                dt: clock.seconds(),
                time: clock.seconds() * k as f64,
                number: k as u64,
                pose: [pose(k - 1), pose(k)],
                threads: &cx.threads,
            },
        );
        if let Some(cache) = cx.cache
            && (k == steps || k.is_multiple_of(clock.keep_every as usize))
        {
            cache.put_state(*key, Arc::new(state.clone()), S::bytes(&state));
        }
    }
    Ok(Arc::new(state))
}

/// Refuse `v` outside `range` (a NaN is outside every range).
fn within(field: &str, v: f64, range: std::ops::RangeInclusive<f64>) -> Result<(), PixlError> {
    if range.contains(&v) {
        return Ok(());
    }
    Err(PixlError::invalid(
        field,
        format!("must be in {}..={}, got {v}", range.start(), range.end()),
    ))
}

/// Refuse a vector with a number that is not finite.
fn finite3(field: &str, v: &[f64; 3]) -> Result<(), PixlError> {
    match v.iter().position(|c| !c.is_finite()) {
        Some(i) => Err(PixlError::invalid(
            &format!("{field}[{i}]"),
            "must be finite",
        )),
        None => Ok(()),
    }
}
