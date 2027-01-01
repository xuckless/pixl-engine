//! Planes and masks as nodes: the mask model (`crate::color::mask`) taken
//! apart into one node per step. A mask component's plane is built in the
//! order the model states, **shape → smooth → feather → refine → contrast →
//! shift → invert → opacity → mode**; here each arrow is an edge.
//!
//! * **Generators** make a coverage plane from a shape. Every one has a
//!   `frame` port: the picture the mask is for. Its extent is the mask's
//!   frame (a normalised shape is a fraction of it); its pixels are read only
//!   by the shapes that key them (range, wand, edges). Their maths is the
//!   mask executor's (`mask_run::plan` + `evaluate` on a one-shape mask), not
//!   a second copy of it.
//! * **Shapers** (`PlaneGrow`, `PlaneSmooth`, `PlaneFeather`, `PlaneContrast`,
//!   `PlaneCurve`, `PlaneShift`) call `mask_raster`'s primitives over the input's window of
//!   the frame; each states its reach in pixels. The frame is the input
//!   plane's extent.
//! * **Algebra** (`PlaneCombine`, `PlaneInvert`, `PlaneOpacity`) is
//!   per-sample.
//! * **`PlaneRefine`** snaps a plane to a picture's edges (the four
//!   `Refine` methods). The three that solve over the frame ask for the
//!   whole input and make the whole frame's answer, then cut: a region of it
//!   is the full render cut, exactly.
//!
//! The lowering from a whole [`crate::color::mask::Mask`] is
//! `graph::lower::masks::mask_to_nodes`.

use std::sync::Arc;

use crate::error::PixlError;
use crate::framing::Window;
use crate::graph::{
    Arity, EvalCx, Inputs, PlanCx, PlaneRole, PlaneValue, PortSpec, Reach, Rect, Value, ValueType,
};

/// The generators' picture port.
pub(crate) const FRAME: usize = 0;
/// The shapers' plane port.
pub(crate) const PLANE: usize = 0;

/// The frame's `window` for a rectangle `r` of the canvas grid inside the
/// frame `frame` (the frame's origin is the window's origin).
pub(crate) fn window_of(frame: Rect, r: Rect) -> Window {
    Window {
        frame_width: frame.width,
        frame_height: frame.height,
        x: (r.x - frame.x).max(0) as u32,
        y: (r.y - frame.y).max(0) as u32,
        width: r.width,
        height: r.height,
    }
}

/// A coverage plane on `rect`, cut to `out`.
pub(crate) fn coverage(rect: Rect, data: Vec<f32>, out: Rect) -> Value {
    Value::Plane(PlaneValue::cut(
        &Arc::new(PlaneValue {
            rect,
            data,
            role: PlaneRole::Coverage,
        }),
        out,
    ))
}

/// Refuse a plane that is not coverage (the algebra and the shapers work on
/// `0..=1` weights).
pub(crate) fn coverage_in<'a>(
    p: Option<&'a Arc<PlaneValue>>,
    port: &str,
) -> Result<&'a Arc<PlaneValue>, PixlError> {
    match p {
        Some(p) if p.role == PlaneRole::Coverage => Ok(p),
        Some(p) => Err(PixlError::invalid(
            "inputs",
            format!(
                "{port} is a {:?} plane; this node takes Coverage (use MaskFromPlane)",
                p.role
            ),
        )),
        None => Err(PixlError::invariant(port, "no plane")),
    }
}

/// How far an op reads past each output pixel.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ReadReach {
    /// It reads no sample of the input.
    Nothing,
    /// A band of this many pixels around the output pixel (0: the pixel).
    Within(usize),
    /// The whole input frame.
    Whole,
}

impl ReadReach {
    /// A reach counted in pixels by code that states "the whole frame" as
    /// `usize::MAX` (`color::detail::edge_reach`, `mask_run::refine_reach`).
    pub(crate) fn of_px(px: usize) -> ReadReach {
        match px {
            usize::MAX => ReadReach::Whole,
            r => ReadReach::Within(r),
        }
    }

    /// The input rectangle this reach asks for `out`.
    pub(crate) fn rect(self, out: Rect) -> Reach {
        match self {
            // Reads no sample, but the picture still carries the asked
            // rectangle: a mask beside its ops takes the wider (item 82),
            // so the frame the geometry is stated on is asked for `out`
            // (grown by whatever follows), not for nothing.
            ReadReach::Nothing => Reach::Rect(out),
            ReadReach::Within(r) => Reach::Rect(out.grow(r)),
            ReadReach::Whole => Reach::Whole,
        }
    }
}

// ── Shapers ─────────────────────────────────────────────────────────────────

/// One in-place step over a coverage plane, for the shapers.
pub(crate) trait Shaper {
    /// Refuse a payload by field.
    fn check(&self) -> Result<(), PixlError>;
    /// Whether the step touches no sample.
    fn is_identity(&self) -> bool;
    /// What is read past each output pixel on a `frame`-sized frame.
    fn reach_px(&self, frame: (u32, u32)) -> ReadReach;
    /// Whether each sample is worked out from itself alone and 0 stays 0:
    /// the plane then marks only where its input does.
    fn keeps_clear(&self) -> bool {
        false
    }
    /// Refuse what the frame's size makes impossible.
    fn check_frame(&self, _frame: (u32, u32)) -> Result<(), PixlError> {
        Ok(())
    }
    /// The step over `plane` (`w × h`, the `window` of its frame).
    fn apply(&self, plane: &mut [f32], window: &Window, threads: usize);
}

pub(crate) fn shaper_ports() -> Vec<PortSpec> {
    vec![PortSpec::new("plane", ValueType::Plane, Arity::Required)]
}

pub(crate) fn shaper_extent(cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
    Ok(cx.input_extent(PLANE))
}

pub(crate) fn shaper_reach<S: Shaper>(s: &S, out: Rect, cx: &PlanCx) -> Reach {
    match cx.input_extent(PLANE) {
        Some(f) => s.reach_px((f.width, f.height)).rect(out),
        None => Reach::Whole,
    }
}

pub(crate) fn shaper_eval<S: Shaper>(
    s: &S,
    cx: &mut EvalCx,
    inputs: &Inputs,
) -> Result<Value, PixlError> {
    let (Some(out), Some(frame)) = (cx.rect, cx.plan.input_extent(PLANE)) else {
        return Err(PixlError::invariant(&cx.field, "no plane to shape"));
    };
    let plane = coverage_in(inputs.plane(PLANE), "plane")?;
    s.check_frame((frame.width, frame.height))?;
    let mut data = plane.data.clone();
    s.apply(
        &mut data,
        &window_of(frame, plane.rect),
        cx.threads.workers(),
    );
    Ok(coverage(plane.rect, data, out))
}

/// The `Op` of a [`Shaper`] payload.
macro_rules! shaper_op {
    ($t:ty) => {
        impl crate::graph::Op for $t {
            fn ports(&self) -> Vec<crate::graph::PortSpec> {
                super::shaper_ports()
            }
            fn output(&self) -> crate::graph::ValueType {
                crate::graph::ValueType::Plane
            }
            fn validate(&self) -> Result<(), crate::error::PixlError> {
                super::Shaper::check(self)
            }
            fn extent(
                &self,
                cx: &crate::graph::PlanCx,
            ) -> Result<Option<crate::graph::Rect>, crate::error::PixlError> {
                super::shaper_extent(cx)
            }
            fn reach(
                &self,
                out: crate::graph::Rect,
                _port: usize,
                cx: &crate::graph::PlanCx,
            ) -> crate::graph::Reach {
                super::shaper_reach(self, out, cx)
            }
            fn identity(&self, _cx: &crate::graph::PlanCx) -> Option<usize> {
                super::Shaper::is_identity(self).then_some(super::PLANE)
            }
            fn ink(&self) -> Option<crate::graph::Ink> {
                super::Shaper::keeps_clear(self)
                    .then_some(crate::graph::Ink::All(&[super::PLANE]))
            }
            fn takes_short(&self, _port: usize) -> Option<usize> {
                super::Shaper::keeps_clear(self).then_some(0)
            }
            fn eval(
                &self,
                cx: &mut crate::graph::EvalCx,
                inputs: &crate::graph::Inputs,
            ) -> Result<crate::graph::Value, crate::error::PixlError> {
                super::shaper_eval(self, cx, inputs)
            }
        }
    };
}

// ── Generators ──────────────────────────────────────────────────────────────

/// A mask shape as a node's payload.
pub(crate) trait Generator {
    /// The shape this payload states.
    fn shape(&self) -> crate::color::mask::MaskShape;
    /// The space a pixel-reading shape keys in; `None` for geometry.
    fn space(&self) -> Option<&crate::color::grade::GradeSpace> {
        None
    }
    /// What is read past each output pixel on a frame whose shorter side is
    /// `shorter`; a geometry reads nothing.
    fn reads(&self, _shorter: u32) -> ReadReach {
        ReadReach::Nothing
    }
}

/// The mask of one component carrying only the shape: no feather, refine,
/// smooth, contrast or shift, Add, opacity 1.
pub(crate) fn one_shape<G: Generator>(g: &G) -> crate::color::mask::Mask {
    use crate::color::mask::{Feather, Mask, MaskComponent, MaskMode};
    Mask {
        components: vec![MaskComponent {
            shape: g.shape(),
            mode: MaskMode::Add,
            opacity: 1.0,
            invert: false,
            feather: Feather::NONE,
            refine: None,
            smooth: 0.0,
            contrast: 0.0,
            shift: 0.0,
        }],
        edge: None,
        invert: false,
        space: g.space().cloned(),
    }
}

pub(crate) fn generator_ports() -> Vec<PortSpec> {
    vec![PortSpec::new("frame", ValueType::Image, Arity::Required)]
}

pub(crate) fn generator_reach<G: Generator>(g: &G, out: Rect, cx: &PlanCx) -> Reach {
    let Some(f) = cx.input_extent(FRAME) else {
        return Reach::Whole;
    };
    g.reads(f.width.min(f.height)).rect(out)
}

/// [`Op::reads_no_sample`] of a generator: its shape only stands on the frame.
///
/// [`Op::reads_no_sample`]: crate::graph::Op::reads_no_sample
pub(crate) fn generator_looks<G: Generator>(g: &G, cx: &PlanCx) -> bool {
    cx.input_extent(FRAME)
        .is_some_and(|f| matches!(g.reads(f.width.min(f.height)), ReadReach::Nothing))
}

pub(crate) fn generator_eval<G: Generator>(
    g: &G,
    cx: &mut EvalCx,
    inputs: &Inputs,
) -> Result<Value, PixlError> {
    use crate::color::grade_run::Ctx;
    use crate::color::mask_run;
    use crate::graph::ImageValue;
    use crate::graph::nodes::grade_ops::hdr_scale;
    use crate::limits::Cap;

    let (Some(out), Some(img), Some(frame)) =
        (cx.rect, inputs.image(FRAME), cx.plan.input_extent(FRAME))
    else {
        return Err(PixlError::invariant(
            &cx.field,
            "no frame to make a mask for",
        ));
    };
    let reads = g.reads(frame.width.min(frame.height));
    let work = match reads {
        ReadReach::Nothing => out,
        ReadReach::Within(r) => out.grow(r).intersect(frame),
        ReadReach::Whole => frame,
    };
    let plan = mask_run::plan(
        &one_shape(g),
        "mask",
        frame.width,
        frame.height,
        img.channels == 1,
        hdr_scale(&img.colour),
        Cap::new(cx.limits, &cx.field),
    )?;
    let picture = match reads {
        ReadReach::Nothing => None,
        ReadReach::Within(_) | ReadReach::Whole => Some(ImageValue::cut(img, work)?),
    };
    let buf: &[f32] = match &picture {
        Some(p) => p.rgb.cpu()?,
        None => &[],
    };
    let mut ctx = Ctx {
        luma: [0.0; 3],
        clamped: 0,
    };
    let ev = mask_run::evaluate(
        &plan,
        buf,
        img.channels,
        &window_of(frame, work),
        cx.threads.workers(),
        &mut ctx,
    )?;
    cx.detail = Some(ev.report.components.join("; "));
    Ok(coverage(work, ev.plane, out))
}

pub(crate) fn generator_validate<G: Generator>(g: &G) -> Result<(), PixlError> {
    one_shape(g).validate("mask", false)
}

/// The `Op` of a [`Generator`] payload.
macro_rules! generator_op {
    ($t:ty) => {
        impl crate::graph::Op for $t {
            fn ports(&self) -> Vec<crate::graph::PortSpec> {
                super::generator_ports()
            }
            fn output(&self) -> crate::graph::ValueType {
                crate::graph::ValueType::Plane
            }
            fn validate(&self) -> Result<(), crate::error::PixlError> {
                super::generator_validate(self)
            }
            fn extent(
                &self,
                cx: &crate::graph::PlanCx,
            ) -> Result<Option<crate::graph::Rect>, crate::error::PixlError> {
                Ok(cx.input_extent(super::FRAME))
            }
            fn reach(
                &self,
                out: crate::graph::Rect,
                _port: usize,
                cx: &crate::graph::PlanCx,
            ) -> crate::graph::Reach {
                super::generator_reach(self, out, cx)
            }
            fn reads_no_sample(&self, _port: usize, cx: &crate::graph::PlanCx) -> bool {
                super::generator_looks(self, cx)
            }
            fn eval(
                &self,
                cx: &mut crate::graph::EvalCx,
                inputs: &crate::graph::Inputs,
            ) -> Result<crate::graph::Value, crate::error::PixlError> {
                super::generator_eval(self, cx, inputs)
            }
        }
    };
}

pub mod mask_bidirectional_gradient;
pub mod mask_depth_range;
pub mod mask_edges;
pub mod mask_ellipse;
pub mod mask_from_plane;
pub mod mask_linear_gradient;
pub mod mask_polygon;
pub mod mask_radial_gradient;
pub mod mask_range;
pub mod mask_raster;
pub mod mask_rect;
pub mod mask_strokes;
pub mod mask_wand;
pub mod plane_combine;
pub mod plane_contrast;
pub mod plane_curve;
pub mod plane_feather;
pub mod plane_grow;
pub mod plane_invert;
pub mod plane_opacity;
pub mod plane_refine;
pub mod plane_shift;
pub mod plane_smooth;
