//! `Retouch` (`retouch::run`): each step on the picture as the last one left
//! it. The blends are dispatches over the step's own pixels; the serial steps
//! are the CPU's code over what they read (`Step::Host`).

use std::sync::Arc;

use super::exec::Resident;
use super::kernels::{
    Basis, Buf, GpuCx, GpuKernel, GpuWork, HostStep, Layout, Shape, Step, Threads, Upload, Words,
    cut, step,
};
use super::spec::{LAY, RETOUCH};
use crate::ai::session::Sessions;
use crate::color::mask::MaskBounds;
use crate::error::PixlError;
use crate::graph::nodes::grade_ops::hdr_scale;
use crate::graph::nodes::pipeline::retouch::{Resume, Retouch, bounds};
use crate::graph::{PlaneRole, Rect};
use crate::retouch::{DeviceStep, Toward};

fn rect(b: MaskBounds) -> Rect {
    Rect::new(b.x.into(), b.y.into(), b.width, b.height)
}

pub(crate) fn retouch(node: &Retouch, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (k, s, ch, alpha, colour) = cx.image(0)?;
    if ch != node.channels {
        return Err(PixlError::invalid(
            "channels",
            format!("the image has {ch} colour channel(s)"),
        ));
    }
    let Some(frame) = cx.plan.input_extent(0) else {
        return Err(PixlError::invariant(cx.field, "the input has no extent"));
    };
    let geometry = node.geometry(frame, cx.plan.limits)?;
    let (reach, live) = geometry.needs(bounds(cx.out));
    let need = rect(reach);
    if need.intersect(s.rect) != need {
        return Err(PixlError::invariant(
            cx.field,
            format!("the steps need {need:?}, the input covers {:?}", s.rect),
        ));
    }
    let Resume { from, keep } = node.resume::<Resident>(
        cx.kept,
        &cx.plan,
        cx.field,
        cx.session.id,
        &geometry,
        need,
        &live,
        |kept| kept.shape.rect,
    )?;
    let done = from.as_ref().map_or(0, |(n, _)| *n);
    let plan = Arc::new(geometry.with_space(
        &node.retouch.space,
        "retouch",
        ch == 1,
        hdr_scale(&colour),
    )?);
    let layout = |alpha| Layout::Image {
        channels: ch,
        alpha,
        colour,
        basis: Basis::WORKING,
    };
    let mut work = GpuWork::of(layout(alpha));
    let buffer = |work: &mut GpuWork, r: MaskBounds| {
        work.buffers.push(Shape {
            rect: rect(r),
            layout: layout(false),
        });
        Buf::Work(work.buffers.len() - 1)
    };
    let picture = match need == cx.out {
        true => Buf::Output,
        false => {
            work.buffers.push(Shape {
                rect: need,
                layout: layout(alpha),
            });
            Buf::Work(0)
        }
    };
    work.steps
        .push(Step::Kernel(cut(Buf::Input(k), picture.clone())?));
    if let Some((_, kept)) = from {
        // The kept picture's colour over this one's.
        let over = kept.shape.rect;
        let held = Some(Buf::Held(kept));
        let mut lay = step(&LAY, picture.clone(), [held, None, None], LAY.pack())?;
        lay.threads = Threads::Count(over.width * over.height);
        work.steps.push(Step::Kernel(lay));
    }
    for (n, on) in plan
        .on_device(&live, done, ch, cx.threads)
        .into_iter()
        .enumerate()
    {
        let laid = match on {
            DeviceStep::Idle(line) => {
                work.steps.push(Step::Line(line));
                None
            }
            DeviceStep::Blend(b) => {
                let mut plane = |v: Vec<f32>| {
                    work.uploads.push(Upload {
                        shape: Shape {
                            rect: rect(b.over),
                            layout: Layout::Plane {
                                role: PlaneRole::Weight,
                            },
                        },
                        words: Words::Floats(v),
                    });
                    Buf::Upload(work.uploads.len() - 1)
                };
                let weights = plane(b.weights);
                let ((word, dx, dy, desaturate, darken), levels) = match b.toward {
                    Toward::Offset { dx, dy } => ((0, dx as i32, dy as i32, 0.0, 0.0), None),
                    Toward::RedEye { desaturate, darken } => ((1, 0, 0, desaturate, darken), None),
                    Toward::Levels(v) => ((2, 0, 0, 0.0, 0.0), Some(plane(v))),
                };
                let Some([enter, leave]) = plan.space().device_moves() else {
                    return Err(PixlError::invariant(cx.field, "a blend in no device space"));
                };
                let patch = buffer(&mut work, b.over);
                work.steps.push(Step::Kernel(step(
                    &RETOUCH,
                    patch.clone(),
                    [Some(picture.clone()), Some(weights), levels],
                    RETOUCH
                        .pack()
                        .u("toward", word)
                        .i("dx", dx)
                        .i("dy", dy)
                        .f("desaturate", desaturate)
                        .f("darken", darken)
                        .moved("enter", &enter)
                        .moved("leave", &leave),
                )?));
                work.steps.push(Step::Line(b.line));
                Some((patch, b.over))
            }
            DeviceStep::Host { reads, writes } => {
                let from = buffer(&mut work, reads);
                let patch = buffer(&mut work, writes);
                work.steps
                    .push(Step::Kernel(cut(picture.clone(), from.clone())?));
                let (plan, threads) = (plan.clone(), cx.threads);
                let sessions = cx.plan.resources.model_sessions.clone();
                let cache = cx.cache.cloned();
                let ch = usize::from(ch);
                work.steps.push(Step::Host(HostStep {
                    from: vec![from],
                    to: patch.clone(),
                    make: Box::new(move |read, cancel| {
                        let mut px = read.into_iter().next().unwrap_or_default();
                        let sessions = Sessions::of(&sessions);
                        let cache = cache.as_deref();
                        let report =
                            plan.step(n, &mut px, ch, reads, threads, cancel, sessions, cache)?;
                        let row = reads.width as usize * ch;
                        let x = (writes.x - reads.x) as usize * ch;
                        let made = px
                            .chunks_exact(row)
                            .skip((writes.y - reads.y) as usize)
                            .take(writes.height as usize)
                            .flat_map(|r| &r[x..x + writes.width as usize * ch])
                            .copied()
                            .collect();
                        Ok((made, report.line))
                    }),
                }));
                Some((patch, writes))
            }
        };
        if let Some((patch, over)) = laid {
            let mut lay = step(&LAY, picture.clone(), [Some(patch), None, None], LAY.pack())?;
            lay.threads = Threads::Count(over.width * over.height);
            work.steps.push(Step::Kernel(lay));
        }
        if let Some((at, key)) = keep
            && at == n + 1
        {
            let save = buffer(&mut work, reach);
            work.steps
                .push(Step::Kernel(cut(picture.clone(), save.clone())?));
            work.steps.push(Step::Keep(save, key));
        }
    }
    if need != cx.out {
        work.steps.push(Step::Kernel(cut(picture, Buf::Output)?));
    }
    Ok(GpuKernel::Work(work))
}
