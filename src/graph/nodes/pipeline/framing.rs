//! `Framing`: the frame turned (EXIF orientation), straightened, given a
//! perspective transform and cut to its crop, on linear light; what falls
//! outside the source is handled by `outside`. The output is the crop.
//! Replaces `ConvertRequest::framing` (`FramingPlan::apply`).
//!
//! Its reach is exactly what the warp of the asked rectangle reads
//! (`FramingPlan::source_rect`: every tap of every output pixel), turned
//! back through the orientation, and the warp runs on that window alone (`FramedRegion`): a region's pixels are
//! the whole framing's, to the bit (item 19).

use serde::{Deserialize, Serialize};

use super::{canvas_at_origin, image_in, reframed, samples_on};
use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::framing::{FramedRegion, FramingPlan, Orientation, orient_samples};
use crate::graph::{Arity, EvalCx, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType};

/// The framing, as `ConvertRequest::framing` states it.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Framing {
    /// The turn, straighten, transform and crop, as `ConvertRequest` states them.
    pub framing: crate::framing::Framing,
    /// The sink rewrites the output's EXIF orientation tag to 1 (the
    /// source stated one this framing consumed): what the report states.
    #[serde(default)]
    pub exif_orientation_reset: bool,
}

impl Framing {
    pub(crate) fn plan(&self, cx: &PlanCx, threads: usize) -> Result<FramingPlan, PixlError> {
        let canvas = canvas_at_origin(cx)?;
        let (w, h) = if self.framing.orientation.swaps_axes() {
            (canvas.height, canvas.width)
        } else {
            (canvas.width, canvas.height)
        };
        FramingPlan::new(&self.framing, (w, h), threads)
            .map_err(|e| super::renamed(e, "framing", "framing"))
    }

    /// The input's pixels the orientation turns into `turned`, a rectangle
    /// of the turned canvas.
    pub(crate) fn unturned(&self, turned: MaskBounds, cx: &PlanCx) -> Result<Rect, PixlError> {
        let canvas = canvas_at_origin(cx)?;
        self.framing
            .orientation
            .rect_before(turned, (canvas.width, canvas.height))
            .map(rect_of)
            .ok_or_else(|| PixlError::invariant("framing", "a framing that reads no pixel"))
    }
}

/// The warp's window for `out`, a non-empty rectangle of the crop (the
/// output's own pixels): where it writes on the canvas and what it reads.
pub(crate) fn region(plan: &FramingPlan, out: Rect, threads: usize) -> FramedRegion {
    let crop = plan.crop();
    let out = MaskBounds {
        x: crop.x + out.x as u32,
        y: crop.y + out.y as u32,
        width: out.width,
        height: out.height,
    };
    FramedRegion {
        source: plan.source_rect(out, threads),
        out,
    }
}

pub(crate) fn rect_of(b: MaskBounds) -> Rect {
    Rect::new(i64::from(b.x), i64::from(b.y), b.width, b.height)
}

impl Op for Framing {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.framing.validate()
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        if cx.input_extent(0).is_none() {
            return Ok(None);
        }
        let crop = self.plan(cx, 1)?.crop();
        Ok(Some(Rect::new(0, 0, crop.width, crop.height)))
    }

    fn reach(&self, out: Rect, _port: usize, cx: &PlanCx) -> Reach {
        if out.is_empty() {
            return Reach::Rect(Rect::new(0, 0, 0, 0));
        }
        let read = self
            .plan(cx, 1)
            .and_then(|p| self.unturned(region(&p, out, 1).source, cx));
        match read {
            Ok(r) => Reach::Rect(r),
            // Refused again, by field, at evaluation.
            Err(_) => Reach::Whole,
        }
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        (self.framing.orientation == Orientation::Normal
            && self.framing.rotate_degrees == 0.0
            && self
                .framing
                .transform
                .as_ref()
                .is_none_or(|t| t.is_identity())
            && self.framing.crop.is_none()
            // A reset to report is said by this node's own report.
            && !self.exif_orientation_reset)
            .then_some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let img = image_in(inputs, 0, cx)?;
        let plan = self.plan(&cx.plan, cx.threads.workers())?;
        let crop = plan.crop();
        let extent = Rect::new(0, 0, crop.width, crop.height);
        let want = cx.rect.map_or(extent, |r| r.intersect(extent));
        let want = if want.is_empty() { extent } else { want };
        let r = region(&plan, want, cx.threads.workers());
        let before = self.unturned(r.source, &cx.plan)?;
        let (rgb, alpha) = samples_on(img, before)?;
        let turned = |samples: Vec<f32>, unit: usize| {
            if self.framing.orientation == Orientation::Normal {
                return samples;
            }
            let (w, h) = (before.width as usize, before.height as usize);
            orient_samples(&samples, unit, w, h, self.framing.orientation).0
        };
        let (rgb, alpha) = (
            turned(rgb, img.channels as usize),
            alpha.map(|a| turned(a, 1)),
        );
        let framed = plan.apply(
            rgb,
            alpha,
            img.channels as usize,
            (r.source.width, r.source.height),
            Some(&r),
            cx.threads.workers(),
        )?;
        cx.detail = Some(format!("{:?}", plan.report(self.exif_orientation_reset)));
        reframed(img, framed, (want.x, want.y), img.planes, cx)
    }
}
