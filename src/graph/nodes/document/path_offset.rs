//! `PathOffset`: a path grown or shrunk.

use serde::{Deserialize, Serialize};

use super::PathStep;
use crate::document::{LineJoin, VectorPath};
use crate::error::PixlError;
use crate::graph::Geometry;

/// `vector_ops::offset_outline`: the outline moved by `distance` canvas pixels
/// (positive grows the filled area, so holes shrink; the path's ops, fill
/// rule and `inverted` are kept) with `join` at the vertices. **No self-intersection
/// cleanup** (stated in `vector_ops`). Refused by `distance` when not finite.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PathOffset {
    /// Canvas pixels, finite; positive grows the filled area.
    pub distance: f32,
    /// The shape of the moved corners.
    pub join: LineJoin,
}

impl PathStep for PathOffset {
    fn run(
        &self,
        p: &[&Geometry],
        _cx: &crate::graph::EvalCx<'_>,
    ) -> Result<VectorPath, PixlError> {
        crate::vector_ops::offset_outline(p[0], p[0].outline(), self.distance, self.join)
    }
}

path_op!(PathOffset);
