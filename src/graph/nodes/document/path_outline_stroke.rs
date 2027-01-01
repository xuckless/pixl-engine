//! `PathOutlineStroke`: a stroke turned into a filled outline.

use serde::{Deserialize, Serialize};

use super::PathStep;
use crate::document::{VectorPath, VectorStroke};
use crate::error::PixlError;
use crate::graph::Geometry;

/// `vector_ops::outline_stroke`: the closed outline of `stroke` (width,
/// caps, joins with the miter-limit bevel fallback, dashes, and the
/// variable-width profile when stated) around the path, as a path that
/// fills. The paint and opacity of the stroke are not used.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PathOutlineStroke {
    /// The stroke whose outline is made; paint and opacity are ignored.
    pub stroke: VectorStroke,
}

impl PathStep for PathOutlineStroke {
    fn run(
        &self,
        p: &[&Geometry],
        _cx: &crate::graph::EvalCx<'_>,
    ) -> Result<VectorPath, PixlError> {
        crate::vector_ops::outline_stroke(p[0], &self.stroke)
    }
}

path_op!(PathOutlineStroke);
