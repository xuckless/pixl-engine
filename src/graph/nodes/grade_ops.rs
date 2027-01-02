//! `GradeOps`: a run of grade operations in one space, through the grade
//! executor (`crate::color::grade_run`) exactly as a one-layer, one-stage
//! `Normal`, opacity-1, unmasked grade runs them.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::color::grade::{Blend, Grade, GradeLayer, GradeOp, GradeSpace, GradeStage};
use crate::color::grade_run::{self, HdrScale};
use crate::color::master::{EFFECTS_PEAK_NITS, WHITE_NITS};
use crate::error::PixlError;
use crate::framing::Window;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, ColourState, EvalCx, ImageValue, Ink, Inputs, Op, Pixels, PlanCx, PortSpec, Reach, Rect,
    Value, ValueType,
};
use crate::held::Measured;
use crate::limits::Cap;

/// The grade's own path to its one stage; refusals are renamed from it to
/// the payload's (`ops[2].exposure`, `space`).
const STAGE: &str = "grade.layers[0].stages[0]";

/// Colour and tone operations on a picture, in order, in one space.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GradeOps {
    /// The space the operations work in.
    pub space: GradeSpace,
    /// The operations, applied first to last.
    pub ops: Vec<GradeOp>,
}

impl GradeOps {
    pub(crate) fn grade(&self) -> Grade {
        Grade {
            layers: vec![GradeLayer {
                name: String::new(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: vec![GradeStage {
                    space: self.space.clone(),
                    ops: self.ops.clone(),
                }],
            }],
        }
    }
}

/// The grade's refusal named by the payload's fields.
pub(crate) fn renamed(e: PixlError) -> PixlError {
    match e {
        PixlError::InvalidRequest { field, detail } => PixlError::InvalidRequest {
            field: field
                .replace(&format!("{STAGE}."), "")
                .replace(STAGE, "")
                .replace("grade.layers[0].", "")
                .replace("grade.", ""),
            detail,
        },
        other => other,
    }
}

/// The scale an image's headroom gives the grade (1.0 = 203 cd/m²).
pub(crate) fn hdr_scale(colour: &ColourState) -> Option<HdrScale> {
    colour.headroom_nits.map(|peak| HdrScale {
        white_nits: WHITE_NITS,
        peak_nits: peak,
        effects_peak_nits: EFFECTS_PEAK_NITS,
    })
}

/// What `grade` reads for `out` of its frame (the node's extent): `out` grown by
/// its window, or the whole input where an op measures what it is shown
/// (Dehaze's atmospheric light, Denoise's noise), whatever its window is
/// (pitfalls item 19). Where a cache keeps every such measurement, the plan
/// asks for the grown part instead ([`crate::held::Measured`]).
pub(crate) fn reach_of(grade: &Grade, out: Rect, cx: &PlanCx) -> Reach {
    let e = cx.extent.unwrap_or(out);
    let reach = grade_run::grade_reach_held(grade, "grade", e.width, e.height, None);
    match reach.pixels {
        px if px < usize::MAX && reach.measured.is_empty() => Reach::Rect(out.grow(px)),
        _ => Reach::Whole,
    }
}

/// Whether nothing in `grade` measures what it is shown ([`Op::exact`]).
pub(crate) fn is_exact(grade: &Grade) -> bool {
    grade_run::grade_reach_held(grade, "grade", 1, 1, None)
        .measured
        .is_empty()
}

/// Whether `grade` reads its own pixel alone. A spatial op reaches by a
/// fraction of the frame, so it is asked on the largest one.
pub(crate) fn is_local(grade: &Grade) -> bool {
    let side = u32::from(u16::MAX);
    let reach = grade_run::grade_reach_held(grade, "grade", side, side, None);
    reach.pixels == 0 && reach.measured.is_empty()
}

impl Op for GradeOps {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        if self.ops.is_empty() {
            return Ok(());
        }
        self.grade().validate(None).map_err(renamed)
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(0))
    }

    /// The grade's own reach on its frame (the input's extent): `out`
    /// grown by it, or the whole input when an op measures.
    fn reach(&self, out: Rect, _port: usize, cx: &PlanCx) -> Reach {
        reach_of(&self.grade(), out, cx)
    }

    /// No op, or sharpening at amount 0 alone: a wire. Any other op at its
    /// identity still runs, bit-exact in the stage's space, and the moves
    /// into it and back are a round trip (docs/engine/grading.md).
    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        self.ops
            .iter()
            .all(|op| matches!(op, GradeOp::Sharpen(s) if s.amount == 0.0))
            .then_some(0)
    }

    // The alpha is the input's, whatever the ops.
    fn ink(&self) -> Option<Ink> {
        Some(Ink::All(&[0]))
    }

    fn takes_short(&self, _port: usize) -> Option<usize> {
        is_local(&self.grade()).then_some(0)
    }

    fn shows_hidden(&self) -> bool {
        true
    }

    fn exact(&self) -> bool {
        is_exact(&self.grade())
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(img), Some(out), Some(frame)) = (inputs.image(0), cx.rect, cx.plan.extent) else {
            return Err(PixlError::invariant(&cx.field, "no image to grade"));
        };
        if out.is_empty() || self.ops.is_empty() {
            return Ok(Value::Image(ImageValue::cut(img, out)?));
        }
        let grade = self.grade();
        grade.validate(Some(img.channels)).map_err(renamed)?;
        let grey = img.channels == 1;
        let plan = grade_run::plan_at(
            &grade,
            "grade",
            grey,
            hdr_scale(&img.colour),
            frame.width,
            frame.height,
            Cap::new(cx.limits, &cx.field),
            cx.cache.map(|c| (c, cx.plan.resources)),
        )
        .map_err(renamed)?;
        let r = img.rect;
        let window = Window {
            frame_width: frame.width,
            frame_height: frame.height,
            x: (r.x - frame.x) as u32,
            y: (r.y - frame.y) as u32,
            width: r.width,
            height: r.height,
        };
        let mut buf = copy_on(img.rgb.cpu()?, &cx.threads);
        let mut held = Measured::run(cx.measured);
        grade_run::run_checked(
            &mut buf,
            img.channels,
            &window,
            &plan,
            cx.threads.workers(),
            None,
            cx.cancel,
            cx.checks,
            &mut held,
            &cx.field,
        )
        .map_err(renamed)?;
        Measured::add(cx.measured, held.made);
        let graded = Arc::new(ImageValue::new(
            r,
            img.channels,
            Pixels::Cpu(buf),
            img.alpha.as_ref().map(|a| a.copied(&cx.threads)),
            img.colour,
        ));
        Ok(Value::Image(ImageValue::cut(&graded, out)?))
    }
}
