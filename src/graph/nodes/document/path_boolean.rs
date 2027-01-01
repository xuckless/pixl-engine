//! `PathBoolean`: two filled paths combined.

use serde::{Deserialize, Serialize};

use super::PathStep;
use crate::document::VectorPath;
use crate::error::PixlError;
use crate::graph::Geometry;
use crate::vector_ops::BoolOp;

/// `vector_ops::boolean` of `a` and `b`: union, intersect, subtract (`a`
/// minus `b`) or xor. **Not an exact arrangement:** both are rasterised at
/// `resolution` samples per canvas pixel and the result is traced by
/// marching squares, so its accuracy is the resolution's. Refused by
/// `resolution` when not finite and above 0.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PathBoolean {
    /// How the two paths combine.
    pub op: BoolOp,
    /// Samples per canvas pixel, finite and above 0.
    pub resolution: f32,
}

impl PathStep for PathBoolean {
    fn ports(&self) -> &'static [&'static str] {
        &["a", "b"]
    }
    fn run(
        &self,
        p: &[&Geometry],
        cx: &crate::graph::EvalCx<'_>,
    ) -> Result<VectorPath, PixlError> {
        crate::vector_ops::boolean_outlines(
            (p[0], p[0].outline()),
            (p[1], p[1].outline()),
            self.op,
            self.resolution,
            cx.threads.workers(),
            cx.cancel,
        )
    }
}

path_op!(PathBoolean);
