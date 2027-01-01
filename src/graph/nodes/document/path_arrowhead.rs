//! `PathArrowhead`: arrowheads on a path's open ends.

use serde::{Deserialize, Serialize};

use super::PathStep;
use crate::document::VectorPath;
use crate::error::PixlError;
use crate::graph::Geometry;

/// Which ends of an open subpath carry an arrowhead.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ArrowEnds {
    /// The first knot of each open subpath.
    Start,
    /// The last knot of each open subpath.
    End,
    /// The first and last knots.
    Both,
}

/// `vector_ops::arrowhead`: a filled arrowhead of length `size` canvas
/// pixels and half-opening `wing_angle_degrees` at the `ends` of each open
/// subpath.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PathArrowhead {
    /// Which ends get a head.
    pub ends: ArrowEnds,
    /// The head's length from tip to wing, in canvas pixels, above 0.
    pub size: f32,
    /// The angle at the tip between shaft and wing, strictly between 0 and 180.
    pub wing_angle_degrees: f32,
}

impl PathStep for PathArrowhead {
    fn run(
        &self,
        p: &[&Geometry],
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
