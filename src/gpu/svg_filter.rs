//! `SvgFilter` on the device: a pass of `ops/svg_filter.wgsl` a primitive
//! (two for a blur of both axes), on buffers of the filter region used again
//! once their last reader is done. A primitive it has no pass for keeps the
//! node on the CPU.

use super::kernels::{Basis, Buf, GpuCx, GpuKernel, GpuWork, Layout, Shape, Step, i32_of, step};
use super::spec::SVG_FILTER;
use crate::color::hdr::{Mat3, primaries_of_space};
use crate::color::{ColourSpaceRef, pixlrgb};
use crate::error::PixlError;
use crate::graph::Rect;
use crate::graph::nodes::document::plane_blur::gaussian_kernel;
use crate::graph::nodes::effects::svg_filter::{
    EdgeMode, FilterBlend, FilterIn, FilterOp, FilterOperator, FilterSpace, SvgFilter,
    TransferFunction, from_code, pixels, premultiplied,
};

/// What a pass does: `ops/svg_filter.wgsl`'s `kind`.
#[derive(Clone, Copy)]
enum Kind {
    Take = 0,
    Back = 1,
    Move = 2,
    Alpha = 3,
    Flood = 4,
    Offset = 5,
    Blend = 6,
    Composite = 7,
    Matrix = 8,
    Transfer = 9,
    Blur = 10,
}

/// `Move`'s mode that changes nothing.
const AS_IT_IS: u32 = 2;

/// One dispatch: `area` what it makes (clear elsewhere).
struct Pass<'a> {
    kind: Kind,
    mode: u32,
    edge: u32,
    area: Rect,
    bounds: [i64; 4],
    data: &'a [f32],
}

impl<'a> Pass<'a> {
    fn of(kind: Kind, area: Rect) -> Pass<'a> {
        Pass {
            kind,
            mode: 0,
            edge: 0,
            area,
            bounds: [0; 4],
            data: &[],
        }
    }
}

/// The work as it is planned: the region's buffers, those free to use again,
/// and the passes.
struct Passes {
    shape: Shape,
    buffers: Vec<Shape>,
    free: Vec<usize>,
    steps: Vec<Step>,
}

impl Passes {
    fn take(&mut self) -> usize {
        self.free.pop().unwrap_or_else(|| {
            self.buffers.push(self.shape);
            self.buffers.len() - 1
        })
    }

    fn pass(&mut self, dst: Buf, from: [Option<Buf>; 3], pass: Pass) -> Result<(), PixlError> {
        let [x, y, right, bottom] = [
            pass.area.x,
            pass.area.y,
            pass.area.right(),
            pass.area.bottom(),
        ]
        .map(i32_of);
        let area = [x? as u32, y? as u32, right? as u32, bottom? as u32];
        let mut bounds = [0u32; 4];
        for (word, v) in bounds.iter_mut().zip(pass.bounds) {
            *word = i32_of(v)? as u32;
        }
        let fields = SVG_FILTER
            .pack()
            .u("kind", pass.kind as u32)
            .u("mode", pass.mode)
            .u("edge", pass.edge)
            .bits("area", &area)
            .bits("bounds", &bounds)
            .array("data", pass.data);
        self.steps
            .push(Step::Kernel(step(&SVG_FILTER, dst, from, fields)?));
        Ok(())
    }
}

/// `blend.wgsl`'s number of the mode, whose formula is the filter's.
fn blend_mode(mode: FilterBlend) -> u32 {
    match mode {
        FilterBlend::Normal => 0,
        FilterBlend::Darken => 2,
        FilterBlend::Multiply => 3,
        FilterBlend::ColorBurn => 4,
        FilterBlend::Lighten => 7,
        FilterBlend::Screen => 8,
        FilterBlend::ColorDodge => 9,
        FilterBlend::Overlay => 12,
        FilterBlend::SoftLight => 13,
        FilterBlend::HardLight => 14,
        FilterBlend::Difference => 19,
        FilterBlend::Exclusion => 20,
        FilterBlend::Hue => 23,
        FilterBlend::Saturation => 24,
        FilterBlend::Color => 25,
        FilterBlend::Luminosity => 26,
    }
}

/// The operator's number and `Arithmetic`'s four.
fn operator_mode(operator: FilterOperator) -> (u32, [f32; 4]) {
    match operator {
        FilterOperator::Over => (0, [0.0; 4]),
        FilterOperator::In => (1, [0.0; 4]),
        FilterOperator::Out => (2, [0.0; 4]),
        FilterOperator::Atop => (3, [0.0; 4]),
        FilterOperator::Xor => (4, [0.0; 4]),
        FilterOperator::Lighter => (5, [0.0; 4]),
        FilterOperator::Arithmetic(k) => (6, k),
    }
}

/// The four functions as `sf_transfer` reads them.
fn transfer_words(functions: &[TransferFunction; 4]) -> Vec<f32> {
    let mut words = vec![0.0f32; 24];
    for (ch, f) in functions.iter().enumerate() {
        let (kind, numbers, table): (u32, [f32; 3], &[f32]) = match f {
            TransferFunction::Identity => (0, [0.0; 3], &[]),
            TransferFunction::Table(v) => (u32::from(!v.is_empty()), [0.0; 3], v),
            TransferFunction::Discrete(v) => (2 * u32::from(!v.is_empty()), [0.0; 3], v),
            TransferFunction::Linear { slope, intercept } => (3, [*slope, *intercept, 0.0], &[]),
            TransferFunction::Gamma {
                amplitude,
                exponent,
                offset,
            } => (4, [*amplitude, *exponent, *offset], &[]),
        };
        let start = words.len() as f32;
        let [a, b, c] = numbers;
        words[6 * ch..6 * ch + 6].copy_from_slice(&[
            kind as f32,
            a,
            b,
            c,
            start,
            table.len() as f32,
        ]);
        words.extend_from_slice(table);
    }
    words
}

fn matrix_words(m: &Mat3) -> Vec<f32> {
    m.iter().flatten().map(|v| *v as f32).collect()
}

fn space_mode(space: FilterSpace) -> u32 {
    match space {
        FilterSpace::LinearRgb => 0,
        FilterSpace::Srgb => 1,
    }
}

/// Why a step keeps the node on the CPU, if it does.
fn without_a_pass(op: &FilterOp) -> Option<&'static str> {
    match op {
        FilterOp::Image { .. } => Some("feImage"),
        FilterOp::Morphology { .. } => Some("feMorphology"),
        FilterOp::Tile { .. } => Some("feTile"),
        FilterOp::Displacement { .. } => Some("feDisplacementMap"),
        FilterOp::Convolve { .. } => Some("feConvolveMatrix"),
        FilterOp::Turbulence(_) => Some("feTurbulence"),
        FilterOp::Lighting { .. } => Some("a lighting primitive"),
        FilterOp::Flood { .. }
        | FilterOp::Offset { .. }
        | FilterOp::Blend { .. }
        | FilterOp::Composite { .. }
        | FilterOp::Merge { .. }
        | FilterOp::ColourMatrix { .. }
        | FilterOp::Transfer { .. }
        | FilterOp::Blur { .. } => None,
    }
}

pub(crate) fn svg_filter(f: &SvgFilter, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    if let Some(name) = f.steps.iter().find_map(|s| without_a_pass(&s.op)) {
        return Ok(GpuKernel::none(format!("{name} is the CPU's")));
    }
    let (source_input, _, _, _, colour) = cx.image(0)?;
    let primaries = primaries_of_space(&ColourSpaceRef::Srgb)
        .ok_or_else(|| PixlError::invariant(cx.field, "sRGB has primaries"))?;
    let region = f.whole();
    let layout = Layout::Image {
        channels: 3,
        alpha: true,
        colour,
        basis: Basis::WORKING,
    };
    // The step that reads each result, and the source, last.
    let mut last: Vec<Option<usize>> = vec![None; f.steps.len()];
    let mut source_last = None;
    for (i, s) in f.steps.iter().enumerate() {
        for read in s.op.reads() {
            match read {
                FilterIn::Source | FilterIn::SourceAlpha => source_last = Some(i),
                FilterIn::Step(k) => last[k as usize] = Some(i),
            }
        }
    }
    let mut work = Passes {
        shape: Shape {
            rect: region,
            layout,
        },
        buffers: Vec::new(),
        free: Vec::new(),
        steps: Vec::new(),
    };
    let source = work.take();
    let into = matrix_words(&pixlrgb::into_primaries(primaries));
    work.pass(
        Buf::Work(source),
        [Some(Buf::Input(source_input)), None, None],
        Pass {
            data: &into,
            ..Pass::of(Kind::Take, region)
        },
    )?;
    // Each step's buffer and space; none for one that nothing reads.
    let mut made: Vec<Option<(usize, FilterSpace)>> = Vec::with_capacity(f.steps.len());
    for (i, s) in f.steps.iter().enumerate() {
        if last[i].is_none() && i + 1 != f.steps.len() {
            made.push(None);
            continue;
        }
        let space = s.space;
        let area = pixels(s.rect).intersect(region);
        // The inputs in the step's space, in the order the op names them.
        let mut moved = Vec::new();
        let mut read = Vec::new();
        for input in s.op.reads() {
            let (from, kind, mode, as_it_is) = match input {
                FilterIn::Source => (
                    source,
                    Kind::Move,
                    space_mode(space),
                    space == FilterSpace::LinearRgb,
                ),
                FilterIn::SourceAlpha => (source, Kind::Alpha, 0, false),
                FilterIn::Step(k) => {
                    let (buf, was) = made[k as usize].ok_or_else(|| {
                        PixlError::invariant(cx.field, "a step's result is not kept")
                    })?;
                    (buf, Kind::Move, space_mode(space), space == was)
                }
            };
            if as_it_is {
                read.push(Buf::Work(from));
                continue;
            }
            let to = work.take();
            work.pass(
                Buf::Work(to),
                [Some(Buf::Work(from)), None, None],
                Pass {
                    mode,
                    ..Pass::of(kind, region)
                },
            )?;
            moved.push(to);
            read.push(Buf::Work(to));
        }
        let first = read.first().cloned();
        let second = read.get(1).cloned();
        let out = work.take();
        let dst = Buf::Work(out);
        match &s.op {
            FilterOp::Flood { colour } => {
                let [r, g, b] = [colour[0], colour[1], colour[2]].map(|v| from_code(v, space));
                let px = premultiplied([r, g, b, colour[3]]);
                work.pass(
                    dst,
                    [None, None, None],
                    Pass {
                        data: &px,
                        ..Pass::of(Kind::Flood, area)
                    },
                )?;
            }
            FilterOp::Offset { by, .. } => {
                // A move past any region reads clear, however far.
                let far = f64::from(1u32 << 30);
                let [dx, dy] = by.map(|v| (-f64::from(v)).clamp(-far, far));
                let parts = [(dx - dx.floor()) as f32, (dy - dy.floor()) as f32];
                work.pass(
                    dst,
                    [first, None, None],
                    Pass {
                        bounds: [dx.floor() as i64, dy.floor() as i64, 0, 0],
                        data: &parts,
                        ..Pass::of(Kind::Offset, area)
                    },
                )?;
            }
            FilterOp::Blend { mode, .. } => work.pass(
                dst,
                [first, second, None],
                Pass {
                    mode: blend_mode(*mode),
                    ..Pass::of(Kind::Blend, area)
                },
            )?,
            FilterOp::Composite { operator, .. } => {
                let (mode, k) = operator_mode(*operator);
                work.pass(
                    dst,
                    [first, second, None],
                    Pass {
                        mode,
                        data: &k,
                        ..Pass::of(Kind::Composite, area)
                    },
                )?;
            }
            FilterOp::Merge { .. } => {
                if read.is_empty() {
                    work.pass(
                        dst.clone(),
                        [None, None, None],
                        Pass {
                            data: &[0.0; 4],
                            ..Pass::of(Kind::Flood, area)
                        },
                    )?;
                }
                // Each Over those before it, from one buffer into another,
                // the last into the step's.
                let mut under = None;
                for (n, top) in read.iter().enumerate() {
                    let to = match n + 1 == read.len() {
                        true => out,
                        false => work.take(),
                    };
                    work.pass(
                        Buf::Work(to),
                        [Some(top.clone()), under.map(Buf::Work), None],
                        Pass::of(Kind::Composite, area),
                    )?;
                    work.free.extend(under.replace(to).filter(|&b| b != out));
                }
            }
            FilterOp::ColourMatrix { matrix, .. } => work.pass(
                dst,
                [first, None, None],
                Pass {
                    data: matrix,
                    ..Pass::of(Kind::Matrix, area)
                },
            )?,
            FilterOp::Transfer { functions, .. } => {
                let words = transfer_words(functions);
                work.pass(
                    dst,
                    [first, None, None],
                    Pass {
                        data: &words,
                        ..Pass::of(Kind::Transfer, area)
                    },
                )?;
            }
            FilterOp::Blur { input, sigma, edge } => {
                let b = f.rect_of(*input);
                let bounds = [b.x, b.y, i64::from(b.width), i64::from(b.height)];
                let edge = match edge {
                    EdgeMode::Duplicate => 0,
                    EdgeMode::Wrap => 1,
                    EdgeMode::None => 2,
                };
                // The radius, then the weights.
                let axes: Vec<(u32, Vec<f32>)> = (0u32..)
                    .zip(sigma)
                    .filter(|(_, sigma)| **sigma > 0.0)
                    .map(|(axis, sigma)| {
                        let weights = gaussian_kernel(*sigma);
                        let radius = (weights.len() / 2) as f32;
                        let words = std::iter::once(radius)
                            .chain(weights.iter().map(|w| *w as f32))
                            .collect();
                        (axis, words)
                    })
                    .collect();
                let mut from = first;
                if axes.is_empty() {
                    work.pass(
                        dst.clone(),
                        [from.clone(), None, None],
                        Pass {
                            mode: AS_IT_IS,
                            ..Pass::of(Kind::Move, area)
                        },
                    )?;
                }
                for (n, (axis, words)) in axes.iter().enumerate() {
                    // The first of two passes is read past the step's area.
                    let (to, made_over) = match n + 1 == axes.len() {
                        true => (out, area),
                        false => (work.take(), region),
                    };
                    work.pass(
                        Buf::Work(to),
                        [from, None, None],
                        Pass {
                            mode: *axis,
                            edge,
                            bounds,
                            data: words,
                            ..Pass::of(Kind::Blur, made_over)
                        },
                    )?;
                    if to != out {
                        moved.push(to);
                    }
                    from = Some(Buf::Work(to));
                }
            }
            FilterOp::Image { .. }
            | FilterOp::Morphology { .. }
            | FilterOp::Tile { .. }
            | FilterOp::Displacement { .. }
            | FilterOp::Convolve { .. }
            | FilterOp::Turbulence(_)
            | FilterOp::Lighting { .. } => {
                return Err(PixlError::invariant(cx.field, "a primitive with no pass"));
            }
        }
        work.free.append(&mut moved);
        // A result read twice by this step is freed once.
        let mut done: Vec<usize> =
            s.op.reads()
                .into_iter()
                .filter_map(|read| match read {
                    FilterIn::Step(k) if last[k as usize] == Some(i) => {
                        made[k as usize].map(|(buf, _)| buf)
                    }
                    FilterIn::Step(_) | FilterIn::Source | FilterIn::SourceAlpha => None,
                })
                .collect();
        done.sort_unstable();
        done.dedup();
        work.free.extend(done);
        if source_last == Some(i) {
            work.free.push(source);
        }
        made.push(Some((out, space)));
    }
    let (result, space) = made
        .last()
        .copied()
        .flatten()
        .ok_or_else(|| PixlError::invariant(cx.field, "a filter with no step"))?;
    let back = matrix_words(&pixlrgb::from_primaries(primaries));
    work.pass(
        Buf::Output,
        [Some(Buf::Work(result)), None, None],
        Pass {
            mode: space_mode(space),
            data: &back,
            ..Pass::of(Kind::Back, cx.out)
        },
    )?;
    Ok(GpuKernel::Work(GpuWork {
        buffers: work.buffers,
        steps: work.steps,
        ..GpuWork::of(layout)
    }))
}
