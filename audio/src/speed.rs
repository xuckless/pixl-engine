//! How fast recorded sound is read.

use serde::{Deserialize, Serialize};

use crate::{AudioError, within};

/// Source seconds a second of the timeline takes, `0.01..=100`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Speed {
    Constant(f64),
    /// By a line from point to point, held before the first and after the
    /// last; at least one, their times rising.
    Ramp(Vec<SpeedPoint>),
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SpeedPoint {
    /// Seconds from where the reading starts.
    pub at: f64,
    pub speed: f64,
}

impl Speed {
    pub fn validate(&self, field: &str) -> Result<(), AudioError> {
        const SPEEDS: std::ops::RangeInclusive<f64> = 0.01..=100.0;
        match self {
            Speed::Constant(v) => within(format!("{field}.Constant"), *v, SPEEDS),
            Speed::Ramp(points) => {
                if points.is_empty() {
                    return Err(AudioError::invalid(
                        format!("{field}.Ramp"),
                        "needs at least one point",
                    ));
                }
                for (i, p) in points.iter().enumerate() {
                    within(format!("{field}.Ramp[{i}].speed"), p.speed, SPEEDS)?;
                    within(format!("{field}.Ramp[{i}].at"), p.at, 0.0..=1e9)?;
                    if i > 0 && p.at <= points[i - 1].at {
                        return Err(AudioError::invalid(
                            format!("{field}.Ramp[{i}].at"),
                            "must be past the point before",
                        ));
                    }
                }
                Ok(())
            }
        }
    }

    /// The speed `t` seconds in.
    pub fn at(&self, t: f64) -> f64 {
        match self {
            Speed::Constant(v) => *v,
            Speed::Ramp(points) => {
                let after = points.partition_point(|p| p.at <= t);
                match (after.checked_sub(1).map(|k| points[k]), points.get(after)) {
                    (Some(a), Some(b)) => {
                        a.speed + (b.speed - a.speed) * (t - a.at) / (b.at - a.at)
                    }
                    (Some(p), None) => p.speed,
                    (None, Some(p)) => p.speed,
                    (None, None) => 1.0,
                }
            }
        }
    }

    /// The frames read `frame` frames in, at `rate` frames a second. A
    /// constant speed's are exact: a whole number of them at speed 1.
    pub fn frames(&self, frame: f64, rate: f64) -> f64 {
        match self {
            Speed::Constant(v) => v * frame,
            Speed::Ramp(_) => self.passed(frame / rate) * rate,
        }
    }

    /// The source seconds read `t` seconds in: the speed's integral, in
    /// closed form.
    pub fn passed(&self, t: f64) -> f64 {
        match self {
            Speed::Constant(v) => v * t,
            Speed::Ramp(points) => {
                let mut sum = 0.0;
                let mut from = 0.0;
                for p in points {
                    let to = p.at.min(t);
                    if to > from {
                        sum += (to - from) * 0.5 * (self.at(from) + self.at(to));
                        from = to;
                    }
                }
                sum + (t - from) * 0.5 * (self.at(from) + self.at(t))
            }
        }
    }
}
