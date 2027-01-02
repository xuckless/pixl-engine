//! The packers of the masks that read the picture or a file, the guided
//! refine and the masks a block flow carries.

use std::sync::Arc;

use super::exec::Resident;
use super::frame::blur;
use super::kernels::{
    Basis, Buf, GpuCx, GpuKernel, GpuWork, HostStep, Layout, Shape, Step, Upload, Words, cut,
    cut_of, over, painted, step, words,
};
use super::spec::{EDGE, FLOW, GUIDED, KEYED, PLANE_ALGEBRA, Pack};
use crate::color::detail::fast_guided_geometry;
use crate::color::grade::{GradeSpace, HslKey, KeyBand};
use crate::color::mask::{EdgeKey, MaskShape, Refine, RefineGuide};
use crate::color::{mask_run, pixlrgb};
use crate::error::PixlError;
use crate::graph::nodes::grade_ops::hdr_scale;
use crate::graph::nodes::motion::{
    Flows, Luma, flow_frames::FlowFrames, mask_stabilise::MaskStabilise,
    mask_transport::MaskTransport,
};
use crate::graph::nodes::planes::{plane_refine::PlaneRefine, window_of};
use crate::graph::{ColourState, NodeKey, PlaneRole, Rect};

const COVERAGE: Layout = Layout::Plane {
    role: PlaneRole::Coverage,
};

/// Pixel comparisons one flow dispatch makes a block at most, so none runs
/// long enough for a driver to stop it.
const FLOW_READS: i64 = 1 << 20;

/// The most shifts a stabilise counts.
const FLOW_SHIFTS: i64 = 1 << 24;

/// What `KEYED` makes of the picture.
enum Read<'a> {
    Weight(&'a HslKey),
    Luma,
    Colour,
}

/// Raster input `k` read in `space` into `dst`, or why it has no kernel.
fn keyed(
    read: Read,
    space: &GradeSpace,
    (k, channels, colour): (usize, u8, ColourState),
    dst: Buf,
) -> Result<Result<Step, String>, PixlError> {
    let plan = mask_run::plan_space(space, "space", channels == 1, hdr_scale(&colour))?;
    let Some(into) = plan.device_move() else {
        return Ok(Err("the space moves through Little CMS".to_string()));
    };
    let band = |b: &Option<KeyBand>| match b {
        Some(b) => [1.0, b.centre, b.width, b.softness],
        None => [0.0; 4],
    };
    let (what, bands) = match read {
        Read::Weight(key) => (
            0,
            [band(&key.hue), band(&key.saturation), band(&key.luma)].concat(),
        ),
        Read::Luma => (1, vec![0.0; 12]),
        Read::Colour => (2, vec![0.0; 12]),
    };
    let fields = KEYED
        .pack()
        .u("what", what)
        .moved("move", &into)
        .v3("luma", plan.luma)
        .array("bands", &bands);
    let step = step(&KEYED, dst, [Some(Buf::Input(k)), None, None], fields)?;
    Ok(Ok(Step::Kernel(step)))
}

pub(crate) fn range(key: &HslKey, space: &GradeSpace, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (k, _, ch, _, colour) = cx.image(0)?;
    // The CPU's plan refuses a key one channel can't answer
    // (`mask_run::plan`), by the same field.
    MaskShape::Range(*key).validate("mask.components[0].shape", ch == 1)?;
    Ok(
        match keyed(Read::Weight(key), space, (k, ch, colour), Buf::Output)? {
            Ok(step) => GpuKernel::Work(GpuWork {
                steps: vec![step],
                ..GpuWork::of(COVERAGE)
            }),
            Err(why) => GpuKernel::none(why),
        },
    )
}

pub(crate) fn edges(
    key: &EdgeKey,
    space: &GradeSpace,
    frame: Rect,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (k, s, ch, _, colour) = cx.image(0)?;
    let plane = Shape {
        rect: s.rect,
        layout: COVERAGE,
    };
    let luma = match keyed(Read::Luma, space, (k, ch, colour), Buf::Work(0))? {
        Ok(step) => step,
        Err(why) => return Ok(GpuKernel::none(why)),
    };
    let sigma = key.sigma_px(frame.width.min(frame.height));
    let mut steps = vec![luma];
    steps.extend(blur(sigma, [Buf::Work(0), Buf::Work(1), Buf::Work(2)])?);
    let norm = (2.0 * std::f32::consts::PI).sqrt() * sigma;
    steps.push(Step::Kernel(step(
        &EDGE,
        Buf::Output,
        [Some(Buf::Work(2)), None, None],
        EDGE.pack()
            .f("low", key.low / norm)
            .f("high", key.high / norm),
    )?));
    Ok(GpuKernel::Work(GpuWork {
        buffers: vec![plane; 3],
        steps,
        ..GpuWork::of(COVERAGE)
    }))
}

/// A mask file's or a depth map's coverage: read, keyed and brought to the
/// frame by the CPU's own plan, uploaded.
pub(crate) fn file(
    mask: &crate::color::mask::Mask,
    frame: Rect,
    cx: &GpuCx,
) -> Result<GpuKernel, PixlError> {
    let (_, _, ch, _, colour) = cx.image(0)?;
    let plan = mask_run::plan(
        mask,
        "mask",
        frame.width,
        frame.height,
        ch == 1,
        hdr_scale(&colour),
        crate::limits::Cap::new(cx.plan.limits, cx.field),
    )?;
    let mut ctx = crate::color::grade_run::Ctx {
        luma: [0.0; 3],
        clamped: 0,
    };
    let shown = cx.out.intersect(frame);
    let made = mask_run::evaluate(
        &plan,
        &[],
        ch,
        &window_of(frame, shown),
        cx.threads,
        &mut ctx,
    )?;
    Ok(GpuKernel::Work(GpuWork {
        uploads: vec![Upload {
            shape: Shape {
                rect: shown,
                layout: COVERAGE,
            },
            words: Words::Floats(made.plane),
        }],
        steps: vec![Step::Kernel(cut(Buf::Upload(0), Buf::Output)?)],
        ..GpuWork::of(COVERAGE)
    }))
}

pub(crate) fn plane_refine(r: &PlaneRefine, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (p, s) = cx.plane(0)?;
    let (k, _, ch, _, colour) = cx.image(1)?;
    let Some(frame) = cx.plan.input_extent(0) else {
        return Err(PixlError::invariant(cx.field, "no plane to refine"));
    };
    if cx
        .plan
        .input_extent(1)
        .is_none_or(|e| e.intersect(frame) != frame)
    {
        return Err(PixlError::invalid(
            "inputs",
            "the image does not cover the plane's frame",
        ));
    }
    let guided = match &r.refine {
        Refine::Guided(g) => g,
        // A flood in order, and solves over the frame in f64: serial work.
        Refine::EdgeSnap(_) | Refine::BilateralSolver(_) | Refine::Matting(_) => {
            let shown = Shape {
                rect: s.rect,
                layout: Layout::Image {
                    channels: ch,
                    alpha: false,
                    colour,
                    basis: Basis::WORKING,
                },
            };
            let (r, at, threads) = (r.clone(), window_of(frame, s.rect), cx.threads);
            return Ok(GpuKernel::Work(GpuWork {
                buffers: vec![shown, s],
                steps: vec![
                    Step::Kernel(cut(Buf::Input(k), Buf::Work(0))?),
                    Step::Host(HostStep {
                        from: vec![Buf::Input(p), Buf::Work(0)],
                        to: Buf::Work(1),
                        make: Box::new(move |read, _| {
                            let [plane, picture] = <[Vec<f32>; 2]>::try_from(read)
                                .map_err(|_| PixlError::invariant("gpu", "two buffers read"))?;
                            r.refined(plane, (&picture, ch, colour), at, threads)
                        }),
                    }),
                    Step::Kernel(cut(Buf::Work(1), Buf::Output)?),
                ],
                ..GpuWork::of(COVERAGE)
            }));
        }
    };
    let (read, channels, guide) = match guided.guide {
        RefineGuide::Colour => (Read::Colour, 3usize, painted(colour, false)),
        RefineGuide::Luma => (Read::Luma, 1, COVERAGE),
    };
    let mut steps = vec![
        match keyed(read, &r.space, (k, ch, colour), Buf::Work(0))? {
            Ok(step) => step,
            Err(why) => return Ok(GpuKernel::none(why)),
        },
    ];
    let (w, h) = (s.rect.width as usize, s.rect.height as usize);
    let at = window_of(frame, s.rect);
    let (side, radius) = fast_guided_geometry(guided.radius_px(frame.width.min(frame.height)));
    let (x, y) = (at.x as usize, at.y as usize);
    let first = (x / side, y / side);
    let cells = (
        (x + w - 1) / side - first.0 + 1,
        (y + h - 1) / side - first.1 + 1,
    );
    let fields = |pass: u32| {
        GUIDED
            .pack()
            .u("pass", pass)
            .u("channels", channels as u32)
            .i("w", w as i32)
            .i("h", h as i32)
            .i("at_x", x as i32)
            .i("at_y", y as i32)
            .i("side", side as i32)
            .i("radius", radius as i32)
            .i("cell_x", first.0 as i32)
            .i("cell_y", first.1 as i32)
            .i("cells_w", cells.0 as i32)
            .i("cells_h", cells.1 as i32)
            .f("epsilon", guided.epsilon)
    };
    let n = cells.0 * cells.1;
    let (guide_in, plane_in) = (Buf::Work(0), Buf::Input(p));
    for (pass, threads, dst, sources) in [
        (0, n, 1, [guide_in.clone(), plane_in]),
        (1, n, 2, [Buf::Work(1), guide_in.clone()]),
        (2, n, 1, [Buf::Work(2), guide_in.clone()]),
        (3, w * h, 3, [Buf::Work(1), guide_in]),
    ] {
        let [a, b] = sources;
        steps.push(over(
            threads,
            &GUIDED,
            Buf::Work(dst),
            [Some(a), Some(b), None],
            fields(pass),
        )?);
    }
    steps.push(Step::Kernel(cut(Buf::Work(3), Buf::Output)?));
    let coefficients = words(cells.0 * (channels + 1), cells.1);
    Ok(GpuKernel::Work(GpuWork {
        buffers: vec![
            Shape {
                rect: s.rect,
                layout: guide,
            },
            coefficients,
            coefficients,
            s,
        ],
        steps,
        ..GpuWork::of(COVERAGE)
    }))
}

/// The search for each block's shift between two pictures of one size
/// (`clipfx::block_flow`), and the words `FLOW`'s passes share.
struct Search {
    size: [u32; 2],
    block: u32,
    search: i32,
    blocks: [i64; 2],
    blend: [f32; 2],
    luma: [f32; 3],
}

impl Search {
    fn new(size: [u32; 2], block: u32, search: i32, blend: [f32; 2], luma: [f32; 3]) -> Search {
        let blocks = size
            .map(|side| (i64::from(side) + i64::from(block - block / 2) - 1) / i64::from(block));
        Search {
            size,
            block,
            search,
            blocks,
            blend,
            luma,
        }
    }

    /// How many shifts it looks at.
    fn shifts(&self) -> i64 {
        (2 * i64::from(self.search) + 1).pow(2)
    }

    /// The blocks, or one where the picture is too small to have any.
    fn held(&self) -> usize {
        (self.blocks[0].max(1) * self.blocks[1].max(1)) as usize
    }

    /// The words of a buffer of shifts.
    fn found(&self) -> Shape {
        words(3 * self.held(), 1)
    }

    fn pixels(&self) -> usize {
        self.size[0] as usize * self.size[1] as usize
    }

    fn fields(&self, pass: u32, candidates: std::ops::Range<i64>) -> Pack {
        FLOW.pack()
            .u("pass", pass)
            .i("w", self.size[0] as i32)
            .i("h", self.size[1] as i32)
            .i("block", self.block as i32)
            .i("search", self.search)
            .i("across", self.blocks[0].max(1) as i32)
            .i("down", self.blocks[1].max(1) as i32)
            .i("lo", candidates.start as i32)
            .i("hi", candidates.end as i32)
            .v2("blend", self.blend)
            .v3("luma", self.luma)
    }

    /// Picture `from`'s luma.
    fn luma(&self, from: Buf, dst: Buf) -> Result<Step, PixlError> {
        let fields = self.fields(0, 0..0);
        over(self.pixels(), &FLOW, dst, [Some(from), None, None], fields)
    }

    /// Each block's shift from the luma `was` to the luma `now`.
    fn steps(&self, was: Buf, now: Buf, dst: Buf) -> Result<Vec<Step>, PixlError> {
        // A picture smaller than half a block has no block: no candidate, so
        // the shift stays 0.
        let candidates = match self.blocks {
            [0, _] | [_, 0] => 0,
            [_, _] => self.shifts(),
        };
        let each = (FLOW_READS / i64::from(self.block).pow(2)).max(1);
        (0..candidates.max(1))
            .step_by(each as usize)
            .map(|at| {
                over(
                    self.held(),
                    &FLOW,
                    dst.clone(),
                    [Some(was.clone()), Some(now.clone()), None],
                    self.fields(1, at..(at + each).min(candidates)),
                )
            })
            .collect()
    }
}

/// A pair's shifts: the cache's, or to be searched (and kept under the key).
enum Shifts {
    Held(Arc<Resident>),
    Searched(Option<NodeKey>),
}

/// The shifts between frames `pair` of port 0, counted in `flows`.
fn shifts_of(flows: &mut Flows, cx: &GpuCx, pair: [usize; 2]) -> Shifts {
    flows.of += 1;
    let kept = cx.cache.zip(flows.key(cx.read, pair));
    match kept.and_then(|(cache, key)| cache.state(&key)?.downcast::<Resident>().ok()) {
        Some(held) => {
            flows.held += 1;
            Shifts::Held(held)
        }
        None => Shifts::Searched(kept.map(|(_, key)| key)),
    }
}

/// How the mask before is brought to a frame.
enum Carry<'a> {
    /// Moved by the commonest shift under the frame's own mask (one input a
    /// frame), `blend` of it.
    Hold { masks: &'a [usize], blend: f32 },
    /// Each block's by its own shift, tempered (`pass`, `cut`).
    Warp { mask: usize, temper: [f32; 2] },
}

fn carried(block: u32, search: i32, how: Carry, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let frames: Vec<(usize, Shape)> = cx
        .inputs
        .iter()
        .enumerate()
        .filter(|(_, (p, _))| *p == 0)
        .map(|(k, (_, s))| (k, *s))
        .collect();
    let Some(&(_, first)) = frames.first() else {
        return Err(PixlError::invalid("frames", "no frames in the window"));
    };
    if frames.iter().any(|(_, s)| s.rect != first.rect) {
        return Err(PixlError::invalid(
            "frames",
            "the window's frames differ in extent",
        ));
    }
    let (blend, mask) = match how {
        Carry::Hold { masks, blend } => {
            if masks.len() != frames.len() {
                return Err(PixlError::invalid(
                    "masks",
                    format!("{} frames but {} masks", frames.len(), masks.len()),
                ));
            }
            ([blend, 0.0], masks[0])
        }
        Carry::Warp { mask, temper } => (temper, mask),
    };
    let size = [first.rect.width, first.rect.height];
    let search = Search::new(size, block, search, blend, pixlrgb::luma());
    let shifts = search.shifts();
    if shifts > FLOW_SHIFTS {
        return Ok(GpuKernel::none(format!(
            "a search of {} pixels has {shifts} shifts; the kernel counts {FLOW_SHIFTS}",
            search.search
        )));
    }
    let fields = |pass: u32| search.fields(pass, 0..0);
    // Work buffers: the lumas (0, 1), the blocks' shifts (2), the commonest
    // (3), the masks (4, 5), the pairs swapping by the frame; from 6 the
    // shifts of each pair searched to be kept, which nothing may write again.
    const SHIFTS: Buf = Buf::Work(2);
    const COMMONEST: Buf = Buf::Work(3);
    let pixels = search.pixels();
    let luma = |f: usize| search.luma(Buf::Input(frames[f].0), Buf::Work(f % 2));
    let plane = Shape {
        rect: first.rect,
        layout: COVERAGE,
    };
    let mut buffers = vec![plane, plane, search.found(), words(2, 1), plane, plane];
    let mut flows = Flows::new(Luma::Weighted, cx.session.id, size, block, search.search);
    let mut steps = vec![Step::Kernel(step(
        &PLANE_ALGEBRA,
        Buf::Work(4),
        [Some(Buf::Input(mask)), None, None],
        PLANE_ALGEBRA.pack().u("operation", 6).f("amount", 0.0),
    )?)];
    // The last frame whose luma was made.
    let mut made = None;
    for f in 1..frames.len() {
        let (was, now) = (Buf::Work(4 + (f - 1) % 2), Buf::Work(4 + f % 2));
        let found = match shifts_of(&mut flows, cx, [f - 1, f]) {
            Shifts::Held(held) => Buf::Held(held),
            Shifts::Searched(key) => {
                let into = match key {
                    Some(_) => {
                        buffers.push(search.found());
                        Buf::Work(buffers.len() - 1)
                    }
                    None => SHIFTS,
                };
                if made != Some(f - 1) {
                    steps.push(luma(f - 1)?);
                }
                steps.push(luma(f)?);
                made = Some(f);
                let (a, b) = (Buf::Work((f - 1) % 2), Buf::Work(f % 2));
                steps.extend(search.steps(a, b, into.clone())?);
                steps.extend(key.map(|key| Step::Keep(into.clone(), key)));
                into
            }
        };
        match how {
            Carry::Hold { masks, .. } => {
                steps.push(over(
                    shifts as usize,
                    &FLOW,
                    COMMONEST,
                    [None, None, None],
                    fields(2),
                )?);
                steps.push(over(
                    1,
                    &FLOW,
                    COMMONEST,
                    [Some(found), None, None],
                    fields(3),
                )?);
                steps.push(over(
                    pixels,
                    &FLOW,
                    now,
                    [Some(was), Some(Buf::Input(masks[f])), Some(COMMONEST)],
                    fields(4),
                )?);
            }
            Carry::Warp { .. } => steps.push(over(
                pixels,
                &FLOW,
                now,
                [Some(was), Some(found), None],
                fields(5),
            )?),
        }
    }
    steps.push(Step::Kernel(cut(
        Buf::Work(4 + (frames.len() - 1) % 2),
        Buf::Output,
    )?));
    steps.extend(flows.line().map(Step::Line));
    Ok(GpuKernel::Work(GpuWork {
        buffers,
        scratch: shifts as u64,
        steps,
        ..GpuWork::of(COVERAGE)
    }))
}

pub(crate) fn flow_frames(m: &FlowFrames, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let frames: Vec<(usize, Shape)> = cx
        .inputs
        .iter()
        .enumerate()
        .map(|(k, (_, s))| (k, *s))
        .collect();
    let ((a, first), (b, second)) = match frames[..] {
        [_] => return cut_of(cx, 0),
        [a, b] => (a, b),
        _ => return Err(PixlError::invariant(cx.field, "neither one frame nor two")),
    };
    if first.rect != second.rect {
        return Err(PixlError::invalid(
            "source",
            "the window's frames differ in extent",
        ));
    }
    let (
        Layout::Image {
            channels, colour, ..
        },
        Layout::Image {
            channels: channels_b,
            colour: colour_b,
            ..
        },
    ) = (first.layout, second.layout)
    else {
        return Err(PixlError::invariant(cx.field, "a frame is no image"));
    };
    if (channels, colour) != (channels_b, colour_b) {
        return Err(PixlError::invalid(
            "source",
            "two frames differ in channel count or colour state",
        ));
    }
    let size = [first.rect.width, first.rect.height];
    let between = [m.around(cx.plan.at).2 as f32, 0.0];
    // `block_flow` weighs the three channels alike.
    let search = Search::new(size, m.block, m.search as i32, between, [1.0 / 3.0; 3]);
    let mut flows = Flows::new(Luma::Mean, cx.session.id, size, m.block, search.search);
    let (mut buffers, mut steps) = (Vec::new(), Vec::new());
    let shifts = match shifts_of(&mut flows, cx, [0, 1]) {
        Shifts::Held(held) => Buf::Held(held),
        Shifts::Searched(key) => {
            let plane = Shape {
                rect: first.rect,
                layout: COVERAGE,
            };
            buffers = vec![plane, plane, search.found()];
            let (from, to, shifts) = (Buf::Work(0), Buf::Work(1), Buf::Work(2));
            steps.push(search.luma(Buf::Input(a), from.clone())?);
            steps.push(search.luma(Buf::Input(b), to.clone())?);
            steps.extend(search.steps(from, to, shifts.clone())?);
            steps.extend(key.map(|key| Step::Keep(shifts.clone(), key)));
            shifts
        }
    };
    steps.push(Step::Kernel(step(
        &FLOW,
        Buf::Output,
        [Some(Buf::Input(a)), Some(Buf::Input(b)), Some(shifts)],
        search.fields(6, 0..0),
    )?));
    steps.extend(flows.line().map(Step::Line));
    Ok(GpuKernel::Work(GpuWork {
        buffers,
        steps,
        ..GpuWork::of(Layout::Image {
            channels,
            alpha: first.layout.has_alpha() || second.layout.has_alpha(),
            colour,
            basis: Basis::WORKING,
        })
    }))
}

pub(crate) fn mask_stabilise(m: &MaskStabilise, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let masks: Vec<usize> = cx
        .inputs
        .iter()
        .enumerate()
        .filter(|(_, (p, _))| *p == 1)
        .map(|(k, _)| k)
        .collect();
    let how = Carry::Hold {
        masks: &masks,
        blend: m.blend,
    };
    carried(m.flow_block, m.search, how, cx)
}

pub(crate) fn mask_transport(m: &MaskTransport, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (mask, _) = cx.plane(1)?;
    let how = Carry::Warp {
        mask,
        temper: [m.alpha_pass, m.alpha_cut],
    };
    carried(m.flow_block, m.search, how, cx)
}
