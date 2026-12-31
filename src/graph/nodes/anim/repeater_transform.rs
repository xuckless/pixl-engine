//! `RepeaterTransform`: the transform of copy number `copy` of a repeated
//! thing: the delta (rotation, scale about `anchor`, then `offset`)
//! applied `copy` times, `Δ^copy`, under an optional parent. Copy 0 is the
//! identity. Make one per copy (or animate `copy`'s siblings by `offset`
//! curves) and `Place` or `Composite` the thing through each, for image
//! copies; a Geometry copy is the same transform on its owner.
use serde::{Deserialize, Serialize};

use crate::error::PixlError;
use crate::graph::nodes::transform3::{IDENTITY, Transform3, mul};
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// The Transform of copy number `copy` of a repeated thing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RepeaterTransform {
    /// The copy's index, 0..=10000.
    pub copy: u32,
    /// Pixels, per step.
    pub offset: [f64; 2],
    /// Degrees about Z, per step.
    pub rotation: f64,
    /// Per step.
    pub scale: [f64; 2],
    /// The point rotation and scale hold still.
    pub anchor: [f64; 2],
}

impl Op for RepeaterTransform {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new(
            "parent",
            ValueType::Transform,
            Arity::Optional,
        )]
    }
    fn output(&self) -> ValueType {
        ValueType::Transform
    }
    fn validate(&self) -> Result<(), PixlError> {
        let all = [
            self.offset[0],
            self.offset[1],
            self.rotation,
            self.scale[0],
            self.scale[1],
            self.anchor[0],
            self.anchor[1],
        ];
        if self.copy > 10_000 || all.iter().any(|v| !v.is_finite()) {
            return Err(PixlError::invalid(
                "copy",
                "copy at most 10000 and every number finite",
            ));
        }
        Ok(())
    }
    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(super::no_extent(cx))
    }
    fn reach(&self, _out: Rect, _port: usize, _cx: &PlanCx) -> Reach {
        Reach::Whole
    }
    fn eval(&self, _cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let step = Transform3 {
            translate: [
                self.anchor[0] + self.offset[0],
                self.anchor[1] + self.offset[1],
                0.0,
            ],
            rotate: [0.0, 0.0, self.rotation],
            scale: [self.scale[0], self.scale[1], 1.0],
            anchor: [self.anchor[0], self.anchor[1], 0.0],
        }
        .local();
        let copies = (0..self.copy).fold(IDENTITY, |m, _| mul(&m, &step));
        Ok(Value::Transform(match inputs.transform(0) {
            Some(parent) => mul(&parent, &copies),
            None => copies,
        }))
    }
}
