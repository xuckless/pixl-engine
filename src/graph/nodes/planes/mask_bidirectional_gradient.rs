//! `MaskBidirectionalGradient`: Camera Raw's bidirectional gradient.

use serde::{Deserialize, Serialize};

use crate::color::mask::{BidirectionalGradient, MaskShape};

/// Full coverage on a centre line, falling to none at a line on either side
/// (see `BidirectionalGradient`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MaskBidirectionalGradient {
    /// The gradient's three lines and ramp.
    pub gradient: BidirectionalGradient,
}

impl super::Generator for MaskBidirectionalGradient {
    fn shape(&self) -> MaskShape {
        MaskShape::BidirectionalGradient(self.gradient)
    }
}

generator_op!(MaskBidirectionalGradient);
