//! `PlaneCurve`: a plane's coverage through a stated curve.

use serde::{Deserialize, Serialize};

use super::Shaper;
use crate::error::PixlError;
use crate::framing::Window;

/// The most values one curve may state.
const MAX_VALUES: usize = 65_536;

/// Every coverage through the curve `values` states: the first is what 0
/// becomes, the last what 1 becomes, the others evenly between, straight lines
/// joining them. Reads no neighbour (reach 0); the values 0 and 1 are a wire.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneCurve {
    /// 2 to 65536 of them, each `0.0..=1.0`.
    pub values: Vec<f32>,
}

impl PlaneCurve {
    fn at(&self, coverage: f32) -> f32 {
        let last = self.values.len() - 1;
        let place = coverage.clamp(0.0, 1.0) * last as f32;
        let k = (place as usize).min(last - 1);
        let (from, to) = (self.values[k], self.values[k + 1]);
        from + (to - from) * (place - k as f32)
    }
}

impl Shaper for PlaneCurve {
    fn check(&self) -> Result<(), PixlError> {
        if !(2..=MAX_VALUES).contains(&self.values.len()) {
            return Err(PixlError::invalid(
                "values",
                format!("must be 2 to {MAX_VALUES}, got {}", self.values.len()),
            ));
        }
        match self.values.iter().position(|v| !(0.0..=1.0).contains(v)) {
            Some(i) => Err(PixlError::invalid(
                &format!("values[{i}]"),
                "must be in 0.0..=1.0",
            )),
            None => Ok(()),
        }
    }
    fn is_identity(&self) -> bool {
        self.values == [0.0, 1.0]
    }
    fn keeps_clear(&self) -> bool {
        self.values.first() == Some(&0.0)
    }
    fn reach_px(&self, _frame: (u32, u32)) -> super::ReadReach {
        super::ReadReach::Within(0)
    }
    fn apply(&self, plane: &mut [f32], _window: &Window, threads: usize) {
        crate::par::for_each_run(plane, 1, threads, |_, run| {
            for v in run {
                *v = self.at(*v);
            }
        });
    }
}

shaper_op!(PlaneCurve);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_curve_is_its_values_and_straight_between_them() {
        let c = PlaneCurve {
            values: vec![1.0, 0.0, 0.5],
        };
        let seen = [0.0, 0.25, 0.5, 0.75, 1.0].map(|v| c.at(v));
        assert_eq!(seen, [1.0, 0.5, 0.0, 0.25, 0.5]);
    }
}
