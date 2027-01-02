//! Edits to a keyed curve's keys, each a pure function of the curve: put a
//! key in without changing the curve, move one, take one out, and give every
//! segment automatic handles.

use serde::{Deserialize, Serialize};

use super::curve::{Curve, Interp, Key};
use crate::anim::solve_u;
use crate::error::PixlError;
use crate::time::Time;

/// One edit to a [`Curve::Keys`], made by [`Curve::edited`].
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum CurveEdit {
    /// A new key at `at` that leaves the curve as it is: its value is the
    /// curve's, and a Bezier segment is split in two by de Casteljau. Before
    /// the first key and after the last the curve is level, and the new
    /// segment is `Linear`. Refused by `at` where a key stands already, inside
    /// an `EqualPower` segment (no two keys make a part of a quarter sine),
    /// and where a half of a Bezier would need a handle outside itself (both
    /// of the segment's handles very long).
    InsertKey {
        /// When the key sits, on the curve's clock.
        at: Time,
    },
    /// Key `index` to `at` with `value`. It stays between its neighbours. Its
    /// handles, offsets from it, go with it; one that no longer fits its
    /// segment is shortened along its own direction.
    MoveKey {
        /// Which key, from 0.
        index: usize,
        /// Its new time, strictly between its neighbours'.
        at: Time,
        /// Its new value, finite, in the unit of the leaf driven.
        value: f64,
    },
    /// Take key `index` out; a curve keeps at least one. The segment that
    /// joins its neighbours runs as the earlier one's did; a Bezier there
    /// takes the later one's handle at its far end, or none (a zero offset)
    /// where the later segment was not a Bezier.
    RemoveKey {
        /// Which key, from 0.
        index: usize,
    },
    /// Every segment a Bezier with Catmull-Rom tangents, the overshoot
    /// clamped so a run of keys that only rises (or falls) does so all the
    /// way. With `d_k` the slope of the line from key `k` to the next, the
    /// tangent `m_k` of an end key is the slope of its one line; of an inner
    /// key it is 0 where `d_(k-1)·d_k ≤ 0`, else
    /// `(v_(k+1) − v_(k−1)) / (t_(k+1) − t_(k−1))` held to at most
    /// `3·min(|d_(k−1)|, |d_k|)` in size (Fritsch and Carlson's bound). The
    /// handles are a third of the segment in time, so the cubic is the
    /// Hermite one of those tangents.
    AutoHandles,
}

/// The point `u` of the way from `p` to `q`.
fn between(p: [f64; 2], q: [f64; 2], u: f64) -> [f64; 2] {
    [p[0] + (q[0] - p[0]) * u, p[1] + (q[1] - p[1]) * u]
}

fn insert(keys: &mut Vec<Key>, at: Time, value: f64) -> Result<(), PixlError> {
    let i = keys.partition_point(|k| k.at < at);
    if keys.get(i).is_some_and(|k| k.at == at) {
        return Err(PixlError::invalid("at", "a key stands there already"));
    }
    let mut key = Key {
        at,
        value,
        interp: Interp::Linear,
    };
    match i.checked_sub(1) {
        // The curve is level before its first key.
        None => {}
        // And after its last, whose own `interp` ran nothing until now.
        Some(p) if i == keys.len() => keys[p].interp = Interp::Linear,
        Some(p) => {
            let (a, b) = (keys[p].clone(), keys[i].clone());
            match a.interp {
                Interp::Step => key.interp = Interp::Step,
                Interp::Linear => {}
                Interp::EqualPower => {
                    return Err(PixlError::invalid(
                        "at",
                        "an equal-power segment is one quarter sine; a part of it is no segment",
                    ));
                }
                Interp::Bezier { out, in_ } => {
                    let (t0, t1, x) = (a.at.to_f64(), b.at.to_f64(), at.to_f64());
                    let p0 = [t0, a.value];
                    let p1 = [t0 + out[0], a.value + out[1]];
                    let p2 = [t1 + in_[0], b.value + in_[1]];
                    let p3 = [t1, b.value];
                    let u = solve_u(p0[0], p1[0], p2[0], p3[0], x);
                    let q0 = between(p0, p1, u);
                    let q1 = between(p1, p2, u);
                    let q2 = between(p2, p3, u);
                    let (r0, r1) = (between(q0, q1, u), between(q1, q2, u));
                    let s = between(r0, r1, u);
                    let (left, right) = (x - t0 + 1e-9, t1 - x + 1e-9);
                    if q0[0] - t0 > left
                        || s[0] - r0[0] > left
                        || r1[0] - s[0] > right
                        || t1 - q2[0] > right
                    {
                        return Err(PixlError::invalid(
                            "at",
                            "a half of the segment split there would need a handle outside itself",
                        ));
                    }
                    key.value = s[1];
                    key.interp = Interp::Bezier {
                        out: [r1[0] - s[0], r1[1] - s[1]],
                        in_: [q2[0] - t1, q2[1] - b.value],
                    };
                    keys[p].interp = Interp::Bezier {
                        out: [q0[0] - t0, q0[1] - a.value],
                        in_: [r0[0] - s[0], r0[1] - s[1]],
                    };
                }
            }
        }
    }
    keys.insert(i, key);
    Ok(())
}

fn auto_handles(keys: &mut [Key]) {
    let secs: Vec<f64> = keys
        .windows(2)
        .map(|w| (w[1].at - w[0].at).to_f64())
        .collect();
    let slopes: Vec<f64> = keys
        .windows(2)
        .zip(&secs)
        .map(|(w, h)| (w[1].value - w[0].value) / h)
        .collect();
    let tangents: Vec<f64> = (0..keys.len())
        .map(|k| match (k.checked_sub(1), slopes.get(k)) {
            (Some(j), Some(&after)) => {
                let before = slopes[j];
                if before * after <= 0.0 {
                    0.0
                } else {
                    let through = (keys[k + 1].value - keys[j].value) / (secs[j] + secs[k]);
                    let most = 3.0 * before.abs().min(after.abs());
                    through.clamp(-most, most)
                }
            }
            (None, Some(&only)) => only,
            (Some(j), None) => slopes[j],
            (None, None) => 0.0,
        })
        .collect();
    for (i, h) in secs.iter().enumerate() {
        let third = h / 3.0;
        keys[i].interp = Interp::Bezier {
            out: [third, tangents[i] * third],
            in_: [-third, -tangents[i + 1] * third],
        };
    }
}

impl Curve {
    /// This curve with `edit` made to its keys; this one is not changed.
    /// Refused by `curve` when it is not a sound [`Curve::Keys`], and by the
    /// edit's own field as [`CurveEdit`] states.
    pub fn edited(&self, edit: &CurveEdit) -> Result<Curve, PixlError> {
        let Curve::Keys(keys) = self else {
            return Err(PixlError::invalid(
                "curve",
                "only a keyed curve has keys to edit",
            ));
        };
        self.validate("curve")?;
        let mut keys = keys.clone();
        let out_of_range = |index: usize, of: usize| {
            let why = format!("the curve has {of} keys, none at {index}");
            PixlError::invalid("index", why)
        };
        match *edit {
            CurveEdit::InsertKey { at } => {
                at.validate("at")?;
                let value = self.sample(at, "curve", &mut |_| Ok(0.0))?;
                insert(&mut keys, at, value)?;
            }
            CurveEdit::MoveKey { index, at, value } => {
                at.validate("at")?;
                if index >= keys.len() {
                    return Err(out_of_range(index, keys.len()));
                }
                if !value.is_finite() {
                    return Err(PixlError::invalid("value", "must be finite"));
                }
                let early = index.checked_sub(1).is_some_and(|j| at <= keys[j].at);
                if early || keys.get(index + 1).is_some_and(|k| at >= k.at) {
                    return Err(PixlError::invalid(
                        "at",
                        "a key stays between its neighbours; remove and insert to pass one",
                    ));
                }
                keys[index].at = at;
                keys[index].value = value;
                // The two segments that touch the key.
                for i in index.saturating_sub(1)..=index {
                    let Some(next) = keys.get(i + 1).map(|k| k.at) else {
                        continue;
                    };
                    let seg = (next - keys[i].at).to_f64();
                    if let Interp::Bezier { out, in_ } = &mut keys[i].interp {
                        for handle in [out, in_] {
                            let long = handle[0].abs();
                            if long > seg {
                                *handle = handle.map(|v| v * (seg / long));
                            }
                        }
                    }
                }
            }
            CurveEdit::RemoveKey { index } => {
                if index >= keys.len() {
                    return Err(out_of_range(index, keys.len()));
                }
                if keys.len() == 1 {
                    return Err(PixlError::invalid("index", "a keyed curve keeps a key"));
                }
                let gone = keys.remove(index);
                // Only between two keys does a segment join the neighbours.
                if index > 0
                    && index < keys.len()
                    && let Interp::Bezier { in_, .. } = &mut keys[index - 1].interp
                {
                    *in_ = match gone.interp {
                        Interp::Bezier { in_, .. } => in_,
                        Interp::Step | Interp::Linear | Interp::EqualPower => [0.0, 0.0],
                    };
                }
            }
            CurveEdit::AutoHandles => auto_handles(&mut keys),
        }
        Ok(Curve::Keys(keys))
    }
}
