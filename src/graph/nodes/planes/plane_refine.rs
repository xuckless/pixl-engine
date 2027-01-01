//! `PlaneRefine`: snap a plane to the picture's edges.

use serde::{Deserialize, Serialize};

use super::{PLANE, coverage, coverage_in, window_of};
use crate::color::grade::GradeSpace;
use crate::color::mask::Refine;
use crate::color::mask_run;
use crate::error::PixlError;
use crate::framing::Window;
use crate::graph::nodes::grade_ops::hdr_scale;
use crate::graph::{
    Arity, ColourState, EvalCx, ImageValue, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value,
    ValueType,
};

const IMAGE: usize = 1;

/// One of the four refine methods over a coverage plane, guided by the
/// `image`'s pixels read in `space` (see `Refine`): `Guided` (soft, local
/// reach), `EdgeSnap` (hard, the flood over the band), `BilateralSolver` (soft,
/// a grid solve over the frame) and `Matting` (soft, a solve over the band).
/// The frame is the plane's extent; `image` must cover it.
///
/// The last three read the whole frame, so they ask for the whole plane and
/// image and compute the whole frame's answer, then cut: a region of the
/// output is the full render cut, exactly (`exact()` stays true; the cost is
/// the frame's). A refine can select nothing (EdgeSnap where the shape's core
/// is narrower than `2d`, Matting where no known pixel lies inside); that is
/// an empty plane, not an error.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneRefine {
    /// Which refine method runs, with its settings.
    pub refine: Refine,
    /// Where the picture is read for the guide.
    pub space: GradeSpace,
}

impl PlaneRefine {
    fn reach_px(&self, cx: &PlanCx) -> super::ReadReach {
        cx.input_extent(PLANE).map_or(super::ReadReach::Whole, |f| {
            super::ReadReach::of_px(mask_run::refine_reach(&self.refine, (f.width, f.height)))
        })
    }
}

impl PlaneRefine {
    /// `plane` over `w` of its frame, refined by the picture's samples over
    /// the same window; and the method's line.
    pub(crate) fn refined(
        &self,
        mut plane: Vec<f32>,
        (rgb, channels, state): (&[f32], u8, ColourState),
        w: Window,
        threads: usize,
    ) -> Result<(Vec<f32>, String), PixlError> {
        let (colour, luma) =
            mask_run::refine_guide(&self.space, rgb, channels, hdr_scale(&state), threads)?;
        let frame = (w.frame_width, w.frame_height);
        mask_run::refine_plane(
            &mut plane,
            &colour,
            luma,
            (w.width as usize, w.height as usize),
            (w.x as usize, w.y as usize),
            frame,
            &self.refine,
            threads,
        );
        Ok((plane, mask_run::describe_refine(&self.refine, frame)))
    }
}

impl Op for PlaneRefine {
    fn ports(&self) -> Vec<PortSpec> {
        vec![
            PortSpec::new("plane", ValueType::Plane, Arity::Required),
            PortSpec::new("image", ValueType::Image, Arity::Required),
        ]
    }

    fn output(&self) -> ValueType {
        ValueType::Plane
    }

    fn validate(&self) -> Result<(), PixlError> {
        self.refine.validate("refine")
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        Ok(cx.input_extent(PLANE))
    }

    fn reach(&self, out: Rect, _port: usize, cx: &PlanCx) -> Reach {
        self.reach_px(cx).rect(out)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let (Some(out), Some(frame), Some(img)) =
            (cx.rect, cx.plan.input_extent(PLANE), inputs.image(IMAGE))
        else {
            return Err(PixlError::invariant(
                &cx.field,
                "no plane or image to refine",
            ));
        };
        let plane = coverage_in(inputs.plane(PLANE), "plane")?;
        if cx
            .plan
            .input_extent(IMAGE)
            .is_none_or(|e| e.intersect(frame) != frame)
        {
            return Err(PixlError::invalid(
                "inputs",
                "the image does not cover the plane's frame",
            ));
        }
        let picture = ImageValue::cut(img, plane.rect)?;
        let (data, line) = self.refined(
            plane.data.clone(),
            (picture.rgb.cpu()?, picture.channels, picture.colour),
            window_of(frame, plane.rect),
            cx.threads.workers(),
        )?;
        cx.detail = Some(line);
        Ok(coverage(plane.rect, data, out))
    }
}
