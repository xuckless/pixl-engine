//! `PathRoundedCorners`: corners rounded by a radius.

use serde::{Deserialize, Serialize};

use super::PathStep;
use crate::document::VectorPath;
use crate::error::PixlError;
use crate::graph::Geometry;

/// `vector_ops::rounded_corners`: the path is flattened and every vertex of
/// the polyline (curve flattening points too) replaced by an arc of `radius`
/// canvas pixels, clamped to half the shorter neighbouring edge.
/// Refused by `radius` when negative or not finite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PathRoundedCorners {
    /// Canvas pixels, finite and at least 0.
    pub radius: f32,
}

impl PathStep for PathRoundedCorners {
    fn run(
        &self,
        p: &[&Geometry],
        _cx: &crate::graph::EvalCx<'_>,
    ) -> Result<VectorPath, PixlError> {
        crate::vector_ops::rounded_corners(p[0], self.radius)
    }
}

path_op!(PathRoundedCorners);
