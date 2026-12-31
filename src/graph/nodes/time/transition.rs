//! Transitions are not nodes: a crossfade or a dip is an opacity with a
//! curve (a `Sequence` clip's `fade`, or a `Composite`'s `opacity`). These
//! build the [`Curve`]s.

use crate::graph::curve::{Curve, Interp, Key};
use crate::time::Time;

/// 0 at `from`, 1 at `to` (held outside) when `rising`, else 1 then 0. The
/// segment runs by `interp`.
pub fn transition_curve(from: Time, to: Time, rising: bool, interp: Interp) -> Curve {
    let (a, b) = if rising { (0.0, 1.0) } else { (1.0, 0.0) };
    Curve::Keys(vec![
        Key {
            at: from,
            value: a,
            interp,
        },
        Key {
            at: to,
            value: b,
            interp: Interp::Step,
        },
    ])
}

/// The factor of a clip on `[start, start + duration)` with a ramp up over
/// `tin` at its head and down over `tout` at its tail (both `0..=duration`;
/// `None` is none): 1 between the ramps, the lower of the two where they
/// overlap. Linear ramps.
pub fn fade_curve(start: Time, duration: Time, tin: Option<Time>, tout: Option<Time>) -> Curve {
    let end = start + duration;
    let (tin_s, tout_s) = (
        tin.map_or(0.0, Time::to_f64),
        tout.map_or(0.0, Time::to_f64),
    );
    let mut keys: Vec<(Time, f64)> = Vec::new();
    if tin_s + tout_s > duration.to_f64() && tin_s > 0.0 && tout_s > 0.0 {
        // The ramps cross before either reaches 1: one peak.
        let at = start + Time::from_seconds_f64(tin_s * duration.to_f64() / (tin_s + tout_s));
        let peak = (at - start).to_f64() / tin_s;
        keys.extend([(start, 0.0), (at, peak), (end, 0.0)]);
    } else {
        if let Some(t) = tin.filter(|t| t.to_f64() > 0.0) {
            keys.extend([(start, 0.0), (start + t, 1.0)]);
        }
        if let Some(t) = tout.filter(|t| t.to_f64() > 0.0) {
            keys.extend([(end - t, 1.0), (end, 0.0)]);
        }
    }
    keys.dedup_by(|b, a| a.0 >= b.0);
    if keys.is_empty() {
        return Curve::Constant(1.0);
    }
    Curve::Keys(
        keys.into_iter()
            .map(|(at, value)| Key {
                at,
                value,
                interp: Interp::Linear,
            })
            .collect(),
    )
}
