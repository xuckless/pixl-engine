//! `LensCorrection`: a lens's distortion, chromatic aberration (channels
//! placed apart), vignetting and flat field corrected on the image's
//! linear light, by a stated model; the output is the corrected frame
//! (`outside` and the crop decide its size). Its reach is exactly the
//! canvas pixels a frame rectangle's warp reads, so a region decodes only
//! what it needs. `ChannelPlanes::Frame` is PixlRGB's own channels;
//! `ChannelPlanes::Camera` acts on the camera planes the image states
//! (`ImagePlanes::Camera`, set by `RawDevelop`), and is refused on an image
//! in `ImagePlanes::Frame`. Planning the frame reads no planes (the frame's
//! size does not depend on them); the run does.
//! Replaces `ConvertRequest::lens` (`lens::run` in `apply::run_float`).

use serde::{Deserialize, Serialize};

use super::image_in;
use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::graph::value::copy_on;
use crate::graph::{
    Arity, EvalCx, ImagePlanes, Inputs, Op, PlanCx, PortSpec, Reach, Rect, Value, ValueType,
};
use crate::lens::{LensPlan, LensStage, SourceCamera};
use crate::limits::Cap;
use crate::metadata::CameraPlanes;

/// PixlRGB's own primaries: the image is linear PixlRGB, and an image's
/// camera planes already map to it.
const IDENTITY: [[f32; 3]; 3] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// A lens's distortion, colour fringing, vignetting and flat field corrected by a stated model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LensCorrection {
    /// The corrections to apply.
    pub lens: crate::lens::LensCorrection,
    /// The image's colour channels: 1 or 3.
    pub channels: u8,
}

impl LensCorrection {
    pub(crate) fn plan(
        &self,
        canvas: Rect,
        camera: SourceCamera<'_>,
        threads: usize,
        limits: Option<&crate::limits::Limits>,
    ) -> Result<LensPlan, PixlError> {
        if (canvas.x, canvas.y) != (0, 0) {
            return Err(PixlError::invalid(
                "inputs",
                "a lens correction works on a frame at the canvas origin — Place it first",
            ));
        }
        crate::lens::plan(
            &self.lens,
            "lens",
            (canvas.width, canvas.height),
            self.channels,
            camera,
            threads,
            Cap::new(limits, "lens"),
        )
    }
}

/// An image's camera planes as the plan takes them. The plan's camera matrix
/// is camera → frame; the image's is camera → working (PixlRGB). With the
/// frame's own primaries the plan's `planes_to_working` would multiply the
/// two, so the camera matrix is taken back into the frame first (the identity
/// passes through unchanged, bit for bit).
pub(crate) fn camera_in_frame(
    planes: ImagePlanes,
    primaries: [[f32; 3]; 3],
) -> Result<Option<CameraPlanes>, PixlError> {
    let c = match planes {
        ImagePlanes::Frame => return Ok(None),
        ImagePlanes::Camera(c) if primaries == IDENTITY => return Ok(Some(c)),
        ImagePlanes::Camera(c) => c,
    };
    let inv = crate::framing::invert3(&primaries.map(|r| r.map(f64::from))).ok_or_else(|| {
        PixlError::invalid("inputs", "the image's frame primaries are not independent")
    })?;
    let to_frame: [[f64; 3]; 3] = std::array::from_fn(|r| {
        std::array::from_fn(|k| {
            (0..3)
                .map(|j| inv[r][j] * f64::from(c.to_frame[j][k]))
                .sum()
        })
    });
    Ok(Some(CameraPlanes {
        to_frame: to_frame.map(|row| row.map(|v| v as f32)),
        clipped_pixels: c.clipped_pixels,
    }))
}

fn bounds(r: Rect) -> MaskBounds {
    MaskBounds {
        x: r.x.max(0) as u32,
        y: r.y.max(0) as u32,
        width: r.width,
        height: r.height,
    }
}

impl Op for LensCorrection {
    fn ports(&self) -> Vec<PortSpec> {
        vec![PortSpec::new("image", ValueType::Image, Arity::Required)]
    }

    fn output(&self) -> ValueType {
        ValueType::Image
    }

    fn validate(&self) -> Result<(), PixlError> {
        if !matches!(self.channels, 1 | 3) {
            return Err(PixlError::invalid("channels", "1 or 3"));
        }
        self.lens.validate("lens", self.channels == 1)
    }

    fn extent(&self, cx: &PlanCx) -> Result<Option<Rect>, PixlError> {
        let Some(canvas) = cx.input_extent(0) else {
            return Ok(None);
        };
        let (w, h) = self
            .plan(canvas, SourceCamera::Unread, 1, cx.limits)?
            .frame_size();
        Ok(Some(Rect::new(0, 0, w, h)))
    }

    fn reach(&self, out: Rect, _port: usize, cx: &PlanCx) -> Reach {
        let Some(canvas) = cx.input_extent(0) else {
            return Reach::Whole;
        };
        match self.plan(canvas, SourceCamera::Unread, 1, cx.limits) {
            Ok(p) if out.x >= 0 && out.y >= 0 => {
                let s = p.source_rect(p.frame_rect_on_canvas(bounds(out)), 1);
                Reach::Rect(Rect::new(s.x as i64, s.y as i64, s.width, s.height))
            }
            _ => Reach::Whole,
        }
    }

    fn identity(&self, _cx: &PlanCx) -> Option<usize> {
        use crate::lens::{DistortionModel, LateralCaModel, WarpFisheye, WarpRectilinear};
        let rect_identity = |w: &WarpRectilinear| {
            w.k0 == 1.0 && w.k1 == 0.0 && w.k2 == 0.0 && w.k3 == 0.0 && w.p1 == 0.0 && w.p2 == 0.0
        };
        let fisheye_identity = |_: &WarpFisheye| false;
        let distortion_identity = match &self.lens.distortion {
            None => true,
            Some(d) => {
                let map_identity = match &d.model {
                    DistortionModel::Poly3 { k1 } => *k1 == 0.0,
                    DistortionModel::Poly5 { k1, k2 } => *k1 == 0.0 && *k2 == 0.0,
                    DistortionModel::PtLens { a, b, c } => *a == 0.0 && *b == 0.0 && *c == 0.0,
                    DistortionModel::Rectilinear(w) => rect_identity(w),
                    DistortionModel::RectilinearPlanes { red, green, blue } => {
                        rect_identity(red) && rect_identity(green) && rect_identity(blue)
                    }
                    DistortionModel::Fisheye(_) => false,
                    DistortionModel::WarpFisheye(w) => fisheye_identity(w),
                    DistortionModel::WarpFisheyePlanes { red, green, blue } => {
                        fisheye_identity(red) && fisheye_identity(green) && fisheye_identity(blue)
                    }
                };
                d.scale == 1.0 && (d.amount == 0.0 || map_identity)
            }
        };
        let ca_identity = match &self.lens.lateral_ca {
            None => true,
            // `ChannelPlanes::Camera` is refused on an image with no camera
            // planes, identity or not: the plan must run to say so.
            Some(c) if c.planes == crate::lens::ChannelPlanes::Camera => false,
            Some(c) => {
                let pair = |red: bool, blue: bool| c.amount == 0.0 || (red && blue);
                match &c.model {
                    LateralCaModel::Scale { red, blue } => pair(*red == 1.0, *blue == 1.0),
                    LateralCaModel::Poly3 { red, blue } => pair(
                        red.v == 1.0 && red.c == 0.0 && red.b == 0.0,
                        blue.v == 1.0 && blue.c == 0.0 && blue.b == 0.0,
                    ),
                    LateralCaModel::Rectilinear { red, blue } => {
                        pair(rect_identity(red), rect_identity(blue))
                    }
                }
            }
        };
        let vignette_identity = match &self.lens.vignetting {
            None => true,
            Some(v) => v.amount == 0.0 || v.k.iter().all(|&k| k == 0.0),
        };
        let flat_identity = match &self.lens.flat_field {
            None => true,
            // As for lateral CA: `Camera` must reach the plan, identity or not.
            Some(f) if f.planes == crate::lens::ChannelPlanes::Camera => false,
            Some(f) => f.amount == 0.0,
        };
        (distortion_identity && ca_identity && vignette_identity && flat_identity).then_some(0)
    }

    fn eval(&self, cx: &mut EvalCx, inputs: &Inputs) -> Result<Value, PixlError> {
        let img = image_in(inputs, 0, cx)?;
        if img.channels != self.channels {
            return Err(PixlError::invalid(
                "channels",
                format!("the image has {} colour channel(s)", img.channels),
            ));
        }
        let canvas = cx
            .plan
            .input_extent(0)
            .ok_or_else(|| PixlError::invariant(&cx.field, "the input has no extent"))?;
        let camera = camera_in_frame(img.planes, img.primaries)?;
        let plan = self.plan(
            canvas,
            SourceCamera::Known(camera.as_ref()),
            cx.threads.workers(),
            cx.plan.limits,
        )?;
        let out_rect = cx.rect.or(cx.plan.extent).ok_or_else(|| {
            PixlError::invariant(&cx.field, "a lens correction has a planned frame")
        })?;
        let out = plan.frame_rect_on_canvas(bounds(out_rect));
        let stage = LensStage {
            plan: &plan,
            source: bounds(img.rect),
            out,
        };
        let rgb = copy_on(img.rgb.cpu()?, &cx.threads);
        let alpha = match &img.alpha {
            Some(a) => Some(copy_on(a.cpu()?, &cx.threads)),
            None => None,
        };
        // Channels placed apart run in the source's own primaries (pitfall
        // 32): the image's frame primaries, never the working space's.
        let primaries = (plan.needs_primaries() && img.channels == 3).then_some(img.primaries);
        let corrected = crate::lens::run(
            rgb,
            alpha,
            img.channels as usize,
            &stage,
            primaries,
            cx.threads.workers(),
            cx.cancel,
        )?;
        cx.detail = Some(format!("{:?}", plan.report()));
        // The run made `out`; place it in the frame and cut.
        let (rgb, alpha, w, h) = corrected;
        let whole = std::sync::Arc::new(
            crate::graph::ImageValue::new(
                Rect::new(out_rect.x, out_rect.y, w, h),
                img.channels,
                crate::graph::Pixels::Cpu(rgb),
                alpha.map(crate::graph::Pixels::Cpu),
                img.colour,
            )
            .on_planes(img.planes)
            .on_primaries(img.primaries),
        );
        Ok(Value::Image(crate::graph::ImageValue::cut(
            &whole, out_rect,
        )?))
    }
}
