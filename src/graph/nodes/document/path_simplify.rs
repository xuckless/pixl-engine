//! `PathSimplify`: a flattened path with fewer points, within a tolerance.

use serde::{Deserialize, Serialize};

use super::PathStep;
use crate::document::VectorPath;
use crate::error::PixlError;
use crate::graph::Geometry;

/// `vector_ops::simplify`: flatten the path and drop points of the polyline,
/// none further than `tolerance` canvas pixels from the result. The output is
/// corner knots, so a curved input can come out with more knots than it had. Refused by `tolerance` when
/// not finite and above 0.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PathSimplify {
    /// The furthest a dropped point may lie, in canvas pixels, above 0.
    pub tolerance: f32,
}

impl PathStep for PathSimplify {
    fn run(
        &self,
        p: &[&Geometry],
        _cx: &crate::graph::EvalCx<'_>,
    ) -> Result<VectorPath, PixlError> {
        crate::vector_ops::simplify(p[0], self.tolerance)
    }
}

path_op!(PathSimplify);
