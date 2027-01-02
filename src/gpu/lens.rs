//! `LensCorrection` (`lens::run`): the gains on the source's own pixels, the
//! warp, the gains on the corrected frame.

use super::kernels::{
    Basis, Buf, GpuCx, GpuKernel, GpuWork, KernelStep, Layout, Reading, Shape, Step, Upload, Words,
    cut, gather, kernel_of, step,
};
use super::spec::{LENS, LENS_GAIN, Sampler};
use crate::color::hdr::{Mat3, mul};
use crate::error::PixlError;
use crate::graph::nodes::pipeline::lens_correction::{LensCorrection, camera_in_frame};
use crate::lens::{DeviceVignetting, SourceCamera};

const SAME: Mat3 = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];

/// One pass of gains: `moves` into the flat field's planes and out of them,
/// its factors, the vignetting, `at` from the output pixel to its canvas
/// point.
struct Gains<'a> {
    moves: Option<[Mat3; 2]>,
    flat: Option<Buf>,
    vignetting: Option<&'a DeviceVignetting<'a>>,
    at: [i32; 2],
}

impl Gains<'_> {
    fn any(&self) -> bool {
        self.moves.is_some() || self.flat.is_some() || self.vignetting.is_some()
    }

    fn step(self, from: Buf, dst: Buf) -> Result<KernelStep, PixlError> {
        let [into, back] = self.moves.unwrap_or([SAME; 2]);
        let f32s = |m: Mat3| m.map(|r| r.map(|v| v as f32));
        let (numbers, k) = match self.vignetting {
            Some(v) => (v.numbers, v.k),
            None => ([0.0; 6], &[][..]),
        };
        step(
            &LENS_GAIN,
            dst,
            [Some(from), self.flat, None],
            LENS_GAIN
                .pack()
                .u("moved", u32::from(self.moves.is_some()))
                .m3("into", f32s(into))
                .m3("back", f32s(back))
                .i("ox", 0)
                .i("oy", 0)
                .i("cx", self.at[0])
                .i("cy", self.at[1])
                .array("vignetting", &numbers)
                .u("terms", k.len() as u32)
                .array("k", &k.iter().map(|v| *v as f32).collect::<Vec<f32>>()),
        )
    }
}

pub(crate) fn lens_correction(node: &LensCorrection, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (k, s, ch, alpha, colour) = cx.image(0)?;
    if ch != node.channels {
        return Err(PixlError::invalid(
            "channels",
            format!("the image has {ch} colour channel(s)"),
        ));
    }
    let Some(canvas) = cx.plan.input_extent(0) else {
        return Err(PixlError::invariant(cx.field, "the input has no extent"));
    };
    let basis = match s.layout {
        Layout::Image { basis, .. } => basis,
        Layout::Plane { .. } | Layout::Bytes { .. } => Basis::WORKING,
    };
    let camera = camera_in_frame(basis.planes, basis.primaries)?;
    let camera = SourceCamera::Known(camera.as_ref());
    let plan = node.plan(canvas, camera, cx.threads, cx.plan.limits)?;
    let primaries = basis.primaries;
    let warp = plan.device_warp(primaries, usize::from(ch))?;
    let flat = plan.device_flat(primaries)?;
    let vignetting = plan.device_vignetting();
    if warp.as_ref().is_some_and(|w| w.transparent) && !alpha {
        return Err(PixlError::grade(
            "lens",
            "Outside::Transparent reached the warp without an alpha channel",
        ));
    }
    let output = Shape {
        rect: cx.out,
        layout: Layout::Image {
            channels: ch,
            alpha,
            colour,
            basis,
        },
    };
    let mut work = GpuWork::of(output.layout);
    let origin = plan.origin();
    let origin = [origin.0 as i32, origin.1 as i32];
    let apart = warp.as_ref().and_then(|w| w.planes);

    // On the source: the flat field in its planes, the gain where the light
    // fell, then into the planes the warp places apart.
    if let Some(f) = &flat {
        let (r, stride) = (s.rect, plan.canvas().0 as usize * f.ch);
        let rows = r.y as usize..r.bottom() as usize;
        let across = r.x as usize * f.ch..r.right() as usize * f.ch;
        work.uploads.push(Upload {
            shape: Shape {
                rect: r,
                layout: Layout::Image {
                    channels: f.ch as u8,
                    alpha: false,
                    colour,
                    basis: Basis::WORKING,
                },
            },
            words: Words::Made(
                rows.flat_map(|y| &f.factor[y * stride..][across.clone()])
                    .map(|v| v.to_bits())
                    .collect(),
            ),
        });
    }
    let at_source = Gains {
        moves: match (flat.as_ref().and_then(|f| f.planes), apart) {
            (Some([into, back]), Some([apart, _])) => Some([into, mul(&apart, &back)]),
            (Some(planes), None) => Some(planes),
            (None, Some([apart, _])) => Some([SAME, apart]),
            (None, None) => None,
        },
        flat: flat.as_ref().map(|_| Buf::Upload(0)),
        vignetting: vignetting.as_ref().filter(|v| v.at_source),
        at: [0, 0],
    };
    let mut from = Buf::Input(k);
    if at_source.any() {
        work.buffers.push(s);
        let gained = Buf::Work(work.buffers.len() - 1);
        work.steps.push(Step::Kernel(
            at_source.step(std::mem::replace(&mut from, gained.clone()), gained)?,
        ));
    }

    // On the corrected frame: back out of those planes, then its own gain.
    let on_frame = Gains {
        moves: apart.map(|[_, back]| [SAME, back]),
        flat: None,
        vignetting: vignetting.as_ref().filter(|v| !v.at_source),
        at: origin,
    };
    let warped = match on_frame.any() {
        true => {
            work.buffers.push(output);
            Buf::Work(work.buffers.len() - 1)
        }
        false => Buf::Output,
    };
    work.steps.push(Step::Kernel(match &warp {
        // Nothing moves, so the frame is the canvas.
        None => cut(from, warped.clone())?,
        Some(w) => {
            let read = Reading {
                sampler: Sampler::Kernel,
                kernel: kernel_of(w.resampler, "lens.resampler")?,
                bounds: [
                    0,
                    0,
                    i64::from(plan.canvas().0) - 1,
                    i64::from(plan.canvas().1) - 1,
                ],
                alpha_in: alpha,
            };
            gather(&LENS, read, warped.clone(), [Some(from), None, None], |p| {
                p.u("absolute", u32::from(w.absolute))
                    .array("maps", &w.maps)
                    .i("ox", origin[0])
                    .i("oy", origin[1])
                    .u("transparent", u32::from(w.transparent))
                    .v2("canvas", [plan.canvas().0 as f32, plan.canvas().1 as f32])
            })?
        }
    }));
    if on_frame.any() {
        work.steps
            .push(Step::Kernel(on_frame.step(warped, Buf::Output)?));
    }
    Ok(GpuKernel::Work(work))
}
