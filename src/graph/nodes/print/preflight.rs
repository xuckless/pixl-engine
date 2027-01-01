//! `Preflight`: the inks of a separation against stated press limits.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::separate;
use crate::error::PixlError;
use crate::graph::nodes::pipeline::FileSource;
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};
use crate::print::{PreflightReport, ink_stats, verdict};

/// Whether the effective resolution is checked, and against what.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ResolutionCheck {
    /// No resolution is stated; none is checked.
    NotChecked,
    /// `effective_ppi` (pixels at final size over inches at final size, the
    /// caller's own number) must be at least `ppi_minimum`.
    Check {
        /// Pixels per inch at final size, above 0.
        effective_ppi: f32,
        /// The least acceptable pixels per inch, at least 0.
        ppi_minimum: f32,
    },
}

/// Separate `image` through the CMYK profile and measure the inks: a
/// `Measurement` holding a [`PreflightReport`] (coverage and maxima per
/// plate, the heaviest total ink, pixels over `total_ink_limit`, ink samples
/// under `min_dot`, the resolution check, and a verdict folded from them by
/// the old module's stated rules). The figures sum in fixed 64-row blocks:
/// the same at any thread count. Reads the picture whole and measures what it
/// sees (`exact()` is false); refuses alpha by `image`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Preflight {
    /// The caller's CMYK ICC profile.
    pub profile: FileSource,
    /// The most total ink (C+M+Y+K, each `0..=1`) one pixel may carry,
    /// `0..=4` (`3.0` is a 300 % limit).
    pub total_ink_limit: f32,
    /// The smallest dot that holds, `0..=1`; an ink strictly between 0 and
    /// it is counted. `0` counts nothing.
    pub min_dot: f32,
    /// Whether resolution is judged too.
    pub resolution: ResolutionCheck,
}

impl Op for Preflight {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Measurement
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !self.total_ink_limit.is_finite() || !(0.0..=4.0).contains(&self.total_ink_limit) {
            return Err(PixlError::invalid(
                "total_ink_limit",
                format!(
                    "must be 0.0..=4.0 (four full inks at most), got {}",
                    self.total_ink_limit
                ),
            ));
        }
        if !self.min_dot.is_finite() || !(0.0..=1.0).contains(&self.min_dot) {
            return Err(PixlError::invalid(
                "min_dot",
                format!("must be 0.0..=1.0, got {}", self.min_dot),
            ));
        }
        match self.resolution {
            ResolutionCheck::NotChecked => Ok(()),
            ResolutionCheck::Check {
                effective_ppi,
                ppi_minimum,
            } => {
                if !effective_ppi.is_finite() || effective_ppi <= 0.0 {
                    return Err(PixlError::invalid(
                        "resolution.effective_ppi",
                        format!("must be above 0, got {effective_ppi}"),
                    ));
                }
                if !ppi_minimum.is_finite() || ppi_minimum < 0.0 {
                    return Err(PixlError::invalid(
                        "resolution.ppi_minimum",
                        format!("must be 0 or more, got {ppi_minimum}"),
                    ));
                }
                Ok(())
            }
        }
    }

    fn extent(&self, _cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(None)
    }

    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }

    fn exact(&self) -> bool {
        false
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let Some(image) = inputs.image(0) else {
            return Err(PixlError::invariant(&cx.field, "no image"));
        };
        let (inks, description) = separate(image, &self.profile, &cx.plan, cx.threads.workers())?;
        let (plates, total_ink_max, over, under) = ink_stats(
            &inks,
            image.rect.width,
            image.rect.height,
            self.total_ink_limit,
            self.min_dot,
            cx.threads.workers(),
        );
        let (ppi, minimum) = match self.resolution {
            ResolutionCheck::NotChecked => (None, 0.0),
            ResolutionCheck::Check {
                effective_ppi,
                ppi_minimum,
            } => (Some(effective_ppi), ppi_minimum),
        };
        Ok(Value::Measurement(Arc::new(PreflightReport {
            width: image.rect.width,
            height: image.rect.height,
            profile_description: description,
            plates,
            total_ink_max,
            pixels_over_limit: over,
            pixels_under_min_dot_nonzero: under,
            effective_ppi_ok: ppi.map(|p| p >= minimum),
            verdict: verdict(
                over,
                under,
                self.total_ink_limit,
                self.min_dot,
                ppi,
                minimum,
            ),
        })))
    }
}
