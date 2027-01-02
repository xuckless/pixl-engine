//! `GradeProbe`: one plane from inside a grade layer's run — the coverage
//! of its `group`-th `GradeOp::Masked`, or the key of its `qualifier`-th
//! `GradeOp::Qualifier` — counted in evaluation order, stage by stage, a
//! group's own operations in their place inside it, exactly as the grade
//! executor's probe finds it (`grade_run::Probe`) on the layer's input.
//! The run stops at the plane; the picture is not touched. Replaces
//! `Inspect::GroupMask` and `Inspect::QualifierKey` (and their
//! `Inspect::Beside` planes).

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::{image_in, renamed};
use crate::color::grade::{Blend, Grade, GradeLayer, GradeStage};
use crate::color::grade_run::{self, Probe};
use crate::error::PixlError;
use crate::framing::Window;
use crate::graph::nodes::grade_ops::hdr_scale;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, EvalCx, Inputs, Op, PlanCx, PlaneRole, PlaneValue, PortSpec, Reach, Rect, Value,
    ValueType,
};
use crate::held::Measured;
use crate::limits::Cap;
use crate::request::MaskProbe;

/// Which plane of the layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum LayerPlane {
    /// The `group`-th masked group's coverage (a `Coverage` plane).
    Group {
        /// Counts masked groups from 0, in evaluation order.
        group: u32,
    },
    /// The `qualifier`-th qualifier's key (a `Key` plane).
    Qualifier {
        /// Counts qualifiers from 0, in evaluation order.
        qualifier: u32,
    },
}

/// A grade layer's `stages` run on the input until `plane` is found.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GradeProbe {
    /// The layer's stages, run on the input up to the plane.
    pub stages: Vec<GradeStage>,
    /// Which group's coverage or qualifier's key is output.
    pub plane: LayerPlane,
}

impl GradeProbe {
    pub(crate) fn grade(&self) -> Grade {
        Grade {
            layers: vec![GradeLayer {
                name: String::new(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: self.stages.clone(),
            }],
        }
    }

    fn probe(&self) -> (Probe, PlaneRole) {
        let (mask, role) = match self.plane {
            LayerPlane::Group { group } => (
                MaskProbe::GroupMask { layer: 0, group },
                PlaneRole::Coverage,
            ),
            LayerPlane::Qualifier { qualifier } => (
                MaskProbe::QualifierKey {
                    layer: 0,
                    qualifier,
                },
                PlaneRole::Key,
            ),
        };
        (
            Probe {
                mask,
                beside: false,
            },
            role,
        )
    }
}

/// The grade's refusal named by the payload's fields (`stages[1].ops[0]`,
/// `plane`).
pub(crate) fn named(e: PixlError) -> PixlError {
    let e = renamed(e, "grade.layers[0].", "");
    let e = renamed(e, "inspect.group", "plane.group");
    renamed(e, "inspect.qualifier", "plane.qualifier")
}

impl Op for GradeProbe {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Plane
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.grade().validate(None).map_err(named)
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    /// The layer's whole run's reach: what the plane can read is never
    /// more than the run up to it.
    fn reach(&self, out: Rect, _port: usize, cx: &PlanCx) -> Reach {
        let e = cx.extent.unwrap_or(out);
        let reach = grade_run::grade_reach_held(&self.grade(), "grade", e.width, e.height, None);
        // As `GradeOps::reach`: a measuring op reads the whole input
        // (pitfalls item 19).
        if !reach.measured.is_empty() {
            return Reach::Whole;
        }
        match reach.pixels {
            usize::MAX => Reach::Whole,
            px => Reach::Rect(out.grow(px)),
        }
    }

    fn exact(&self) -> bool {
        grade_run::grade_reach_held(&self.grade(), "grade", 1, 1, None)
            .measured
            .is_empty()
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let img = image_in(inputs, 0, cx)?;
        let (Some(out), Some(frame)) = (cx.rect, cx.plan.extent) else {
            return Err(PixlError::invariant(&cx.field, "no frame to probe"));
        };
        let grade = self.grade();
        grade.validate(Some(img.channels)).map_err(named)?;
        let plan = grade_run::plan_at(
            &grade,
            "grade",
            img.channels == 1,
            hdr_scale(&img.colour),
            frame.width,
            frame.height,
            Cap::new(cx.limits, &cx.field),
            cx.cache.map(|c| (c, cx.plan.resources)),
        )
        .map_err(named)?;
        let r = img.rect;
        let window = Window {
            frame_width: frame.width,
            frame_height: frame.height,
            x: (r.x - frame.x) as u32,
            y: (r.y - frame.y) as u32,
            width: r.width,
            height: r.height,
        };
        let (probe, role) = self.probe();
        let mut buf = copy_on(img.rgb.cpu()?, &cx.threads);
        let mut held = Measured::run(cx.measured);
        let (_, plane) = grade_run::run_checked(
            &mut buf,
            img.channels,
            &window,
            &plan,
            cx.threads.workers(),
            Some(probe),
            cx.cancel,
            cx.checks,
            &mut held,
            &cx.field,
        )
        .map_err(named)?;
        Measured::add(cx.measured, held.made);
        let data =
            plane.ok_or_else(|| PixlError::invariant(&cx.field, "the probe found no plane"))?;
        let whole = Arc::new(PlaneValue {
            rect: r,
            data,
            role,
        });
        Ok(Value::Plane(PlaneValue::cut(&whole, out)))
    }
}
