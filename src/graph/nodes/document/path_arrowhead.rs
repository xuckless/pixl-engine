//! `PathArrowhead`: arrowheads on a path's open ends.

use serde::{Deserialize, Serialize};

use super::PathStep;
use crate::document::VectorPath;
use crate::error::PixlError;

/// Which ends of an open subpath carry an arrowhead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ArrowEnds {
    Start,
    End,
    Both,
}

/// `vector_ops::arrowhead`: a filled arrowhead of length `size` canvas
/// pixels and half-opening `wing_angle_degrees` at the `ends` of each open
/// subpath.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PathArrowhead {
    pub ends: ArrowEnds,
    pub size: f32,
    pub wing_angle_degrees: f32,
}

impl PathStep for PathArrowhead {
    fn run(
        &self,
        p: &[&VectorPath],
        _cx: &crate::graph::EvalCx<'_>,
    ) -> Result<VectorPath, PixlError> {
        let (at_start, at_end) = match self.ends {
            ArrowEnds::Start => (true, false),
            ArrowEnds::End => (false, true),
            ArrowEnds::Both => (true, true),
        };
        crate::vector_ops::arrowhead(p[0], at_start, at_end, self.size, self.wing_angle_degrees)
    }
}

path_op!(PathArrowhead);
