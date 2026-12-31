//! The packers of the nodes that shape a plane: grow, smooth, shift, the
//! stroke band and the bevel. Each works over its input as delivered, as the
//! CPU's does, and cuts the answer to the node's rectangle.

use super::kernels::{
    Buf, GpuCx, GpuKernel, GpuWork, KernelStep, Layout, Shape, Step, Threads, algebra, boxes, cut,
    f32s, i32_of, step, words,
};
use super::spec::{BAND, BEVEL, DISC, EXTREME, PLANE_ALGEBRA, Pack};
use crate::color::mask::FeatherEdge;
use crate::color::mask_raster::{Edges, disc_half_widths};
use crate::document::StrokeAlign;
use crate::error::PixlError;
use crate::graph::nodes::document::plane_bevel::{BevelSide, PlaneBevel};
use crate::graph::nodes::document::plane_stroke_band::PlaneStrokeBand;
use crate::graph::nodes::planes::{
    mask_from_plane::MaskFromPlane, plane_grow::PlaneGrow, plane_shift::PlaneShift,
    plane_smooth::PlaneSmooth, window_of,
};
use crate::graph::{PlaneRole, Rect};

/// Rows of a disc one dispatch folds.
const DISC_ROWS: usize = 32;

/// The plane on port 0 with its frame.
fn framed(cx: &GpuCx) -> Result<(usize, Shape, Rect), PixlError> {
    let (k, s) = cx.plane(0)?;
    let frame = cx
        .plan
        .input_extent(0)
        .ok_or_else(|| PixlError::invariant(cx.field, "no plane to shape"))?;
    Ok((k, s, frame))
}

fn run(
    dst: Buf,
    threads: Threads,
    sources: [Option<Buf>; 3],
    spec: &'static super::spec::OpSpec,
    fields: Pack,
) -> Result<Step, PixlError> {
    Ok(Step::Kernel(KernelStep {
        threads,
        ..step(spec, dst, sources, fields)?
    }))
}

pub(crate) fn mask_from_plane(m: &MaskFromPlane, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    algebra(cx, if m.invert { 7 } else { 6 }, 0.0, false)
}

pub(crate) fn plane_grow(g: &PlaneGrow, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (k, s, frame) = framed(cx)?;
    let r = g.px((frame.width, frame.height));
    let e = Edges::of(&window_of(frame, s.rect), FeatherEdge::Zero);
    let zero = |side: FeatherEdge| match side {
        FeatherEdge::Zero => r as i32,
        FeatherEdge::Extend => 0,
    };
    let sides = [[zero(e.left), zero(e.right)], [zero(e.top), zero(e.bottom)]];
    let mut steps = Vec::new();
    let mut from = Buf::Input(k);
    for (axis, [lo, hi]) in sides.into_iter().enumerate() {
        // Each step widens the window by at most itself and one more.
        let mut held = 0;
        while held < r {
            let stride = (2 * held + 1).min(r - held);
            held += stride;
            let last = held == r;
            let to = steps.len() % 2;
            steps.push(run(
                Buf::Work(to),
                Threads::Destination,
                [Some(from), None, None],
                &EXTREME,
                EXTREME
                    .pack()
                    .u("axis", axis as u32)
                    .i("stride", stride as i32)
                    .u("shrink", u32::from(g.grow <= 0.0))
                    .i("zero_lo", if last { lo } else { 0 })
                    .i("zero_hi", if last { hi } else { 0 }),
            )?);
            from = Buf::Work(to);
        }
    }
    steps.push(Step::Kernel(cut(from, Buf::Output)?));
    Ok(GpuKernel::Work(GpuWork {
        buffers: vec![s, s],
        steps,
        ..GpuWork::of(s.layout)
    }))
}

pub(crate) fn plane_smooth(m: &PlaneSmooth, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (_, _, frame) = framed(cx)?;
    let s = m.px((frame.width, frame.height));
    if s == 0 {
        return super::kernels::cut_of(cx, 0);
    }
    let k = ((s * (s + 1)) as f64).sqrt() * (2.0 * std::f64::consts::PI).sqrt();
    let harden = step(
        &PLANE_ALGEBRA,
        Buf::Output,
        [Some(Buf::Work(0)), None, None],
        PLANE_ALGEBRA.pack().u("operation", 8).f("amount", k as f32),
    )?;
    boxes(cx, s, [1.0; 4], harden)
}

pub(crate) fn plane_shift(p: &PlaneShift, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (k, s, frame) = framed(cx)?;
    let (n, f) = p.nf((frame.width, frame.height));
    if n == 0 && f <= 0.0 {
        return super::kernels::cut_of(cx, 0);
    }
    let (w, h) = (s.rect.width as usize, s.rect.height as usize);
    // The discs folded, each its half widths by row from its centre.
    let discs: Vec<(usize, Vec<usize>)> = std::iter::once(n)
        .chain((f > 0.0).then_some(n + 1))
        .map(|rho| (rho, disc_half_widths(rho)))
        .collect();
    let pad = n + 1;
    let pixels = s.rect.pixels();
    let fields = |pass: u32, level: u32, which: usize, rho: usize, rows: std::ops::Range<usize>| {
        DISC.pack()
            .u("pass", pass)
            .i("w", w as i32)
            .i("h", h as i32)
            .i("pad", pad as i32)
            .f("sign", if p.shift > 0.0 { 1.0 } else { -1.0 })
            .i("rho", rho as i32)
            .u("which", which as u32)
            .u("level", level)
            .i("lo", rows.start as i32)
            .i("hi", rows.end as i32)
            .f("blend", f)
    };
    let table = Threads::Count(((w + pad) * h) as u32);
    let mut steps = vec![run(
        Buf::Work(0),
        table,
        [Some(Buf::Input(k)), None, None],
        &DISC,
        fields(0, 0, 0, 0, 0..0),
    )?];
    let levels = (2 * (pad) + 1).ilog2();
    for level in 0..=levels {
        let at = level as usize % 2;
        if level > 0 {
            steps.push(run(
                Buf::Work(at),
                table,
                [Some(Buf::Work(1 - at)), None, None],
                &DISC,
                fields(1, level, 0, 0, 0..0),
            )?);
        }
        for (which, (rho, half)) in discs.iter().enumerate() {
            // The half widths fall from the centre out, so a level's rows
            // are consecutive.
            let of = |hw: &usize| (2 * hw + 1).ilog2();
            let first = half.iter().take_while(|hw| of(hw) > level).count();
            let end = half.iter().take_while(|hw| of(hw) >= level).count();
            for from in (first..end).step_by(DISC_ROWS) {
                steps.push(run(
                    Buf::Work(2),
                    Threads::Count(pixels as u32),
                    [Some(Buf::Work(at)), None, None],
                    &DISC,
                    fields(2, level, which, *rho, from..(from + DISC_ROWS).min(end)),
                )?);
            }
        }
    }
    steps.push(run(
        Buf::Work(2),
        Threads::Destination,
        [None, None, None],
        &DISC,
        fields(3, 0, 0, 0, 0..0),
    )?);
    steps.push(Step::Kernel(cut(Buf::Work(2), Buf::Output)?));
    Ok(GpuKernel::Work(GpuWork {
        buffers: vec![words(w + pad, h), words(w + pad, h), s],
        scratch: 2 * pixels as u64,
        steps,
        ..GpuWork::of(s.layout)
    }))
}

pub(crate) fn plane_stroke_band(b: &PlaneStrokeBand, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (k, s) = cx.plane(0)?;
    let (w, h) = (s.rect.width as usize, s.rect.height as usize);
    let width = f64::from(b.width) * cx.plan.scale.to_f64();
    let (lo, hi) = match b.align {
        StrokeAlign::Inside => (-width, 0.0),
        StrokeAlign::Center => (-width / 2.0, width / 2.0),
        StrokeAlign::Outside => (0.0, width),
    };
    let fields = |pass: u32, axis: usize, stride: usize| {
        BAND.pack()
            .u("pass", pass)
            .i("w", w as i32)
            .i("h", h as i32)
            .u("axis", axis as u32)
            .i("stride", stride as i32)
            .f("lo", lo as f32)
            .f("hi", hi as f32)
    };
    let threads = Threads::Count(s.rect.pixels() as u32);
    let mut steps = vec![run(
        Buf::Work(0),
        threads,
        [Some(Buf::Input(k)), None, None],
        &BAND,
        fields(0, 0, 0),
    )?];
    let mut at = 0;
    // Distances past the band's far edge need not be known.
    let known = (width.ceil() as usize).saturating_add(2);
    for (axis, len) in [w, h].into_iter().enumerate() {
        let mut stride = 1;
        while stride <= known.min(len.saturating_sub(1)) {
            steps.push(run(
                Buf::Work(1 - at),
                threads,
                [Some(Buf::Work(at)), None, None],
                &BAND,
                fields(1, axis, stride),
            )?);
            at = 1 - at;
            stride *= 2;
        }
    }
    steps.push(run(
        Buf::Work(2),
        threads,
        [Some(Buf::Work(at)), Some(Buf::Input(k)), None],
        &BAND,
        fields(2, 0, 0),
    )?);
    steps.push(Step::Kernel(cut(Buf::Work(2), Buf::Output)?));
    Ok(GpuKernel::Work(GpuWork {
        buffers: vec![words(2 * w, h), words(2 * w, h), s],
        steps,
        ..GpuWork::of(s.layout)
    }))
}

pub(crate) fn plane_bevel(b: &PlaneBevel, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (alpha, _) = cx.plane(0)?;
    let (blur, _) = cx.plane(1)?;
    let frame = cx.plan.input_extent(1).unwrap_or(cx.out);
    let theta = f64::from(b.angle_degrees).to_radians();
    let light = f32s([theta.cos(), theta.sin()]);
    let fields = BEVEL
        .pack()
        .i("lo_x", i32_of(frame.x)?)
        .i("lo_y", i32_of(frame.y)?)
        .i("hi_x", i32_of(frame.right() - 1)?)
        .i("hi_y", i32_of(frame.bottom() - 1)?)
        .v2("light", [light[0], light[1]])
        .f(
            "scale",
            (2.0 * f64::from(b.size) * cx.plan.scale.to_f64() + 1.0) as f32,
        )
        .f(
            "side",
            match b.side {
                BevelSide::Highlight => 1.0,
                BevelSide::Shadow => -1.0,
            },
        );
    Ok(GpuWork::one(
        Layout::Plane {
            role: PlaneRole::Coverage,
        },
        step(
            &BEVEL,
            Buf::Output,
            [Some(Buf::Input(alpha)), Some(Buf::Input(blur)), None],
            fields,
        )?,
    ))
}
