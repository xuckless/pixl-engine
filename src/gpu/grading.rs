//! The grade on the graph's buffers: a stage's ops as programs run in place, a
//! masked group as its mask's own nodes, its ops on a second picture and a mix
//! through the plane, and a layer mixed over the picture it was given
//! (`GradeOps`, `Adjustment`).

use super::exec::Resident;
use super::kernels::{
    Basis, Buf, DrawStep, GpuCx, GpuKernel, GpuWork, GradeStep, HostStep, KernelStep, Layout,
    Shape, StampStep, Step, blend_fields, coverage_buf, cut, cut_layout, step,
};
use super::plan::Planner;
use super::spatial::{self, holds};
use super::spec::LAYER_MIX;
use super::{HeldCtx, ParityClass, Program, lines};
use crate::color::cms::AnalyticParts;
use crate::color::grade::{
    Blend, BlendMode, ClampedSamples, Grade, GradeLayer, GradeLayerReport, GradeOp, GradeReport,
    GradeSpace, GradeStage, GradeStageReport,
};
use crate::color::grade_run::{
    self, GradePlan, LayerPlan, PlannedOp, StagePlan, qualifiers_in, stage_name,
};
use crate::color::mask::Mask;
use crate::error::PixlError;
use crate::framing::Window;
use crate::graph::nodes::composite::LayerMix;
use crate::graph::nodes::document::adjustment::Adjustment;
use crate::graph::nodes::grade_ops::{GradeOps, hdr_scale, renamed};
use crate::graph::nodes::pipeline::grade_probe::{self, GradeProbe, LayerPlane};
use crate::graph::nodes::planes::window_of;
use crate::graph::{
    ColourState, Few, NodeKey, PlanCx, PlanIn, PlaneRole, Rect, RenderCache, Uid, json_strings,
};
use std::collections::HashMap;
use std::sync::Arc;

/// A node's grade as it is planned: its input picture, over the rectangle it
/// was delivered on, and the work so far.
struct Grading<'a, 'c> {
    cx: &'a GpuCx<'c>,
    held: &'a HeldCtx<'a>,
    frame: Rect,
    window: &'a Window,
    /// The picture's shape, every working picture's too.
    shape: Shape,
    work: GpuWork,
    /// A `GradeOps`'s, with a render cache.
    cuts: Option<Cuts<'c>>,
}

/// Where a `GradeOps` render with a cache stops to keep its picture between
/// two ops, or to start from one kept there, as `Retouch` does between its
/// steps.
struct Cuts<'c> {
    cache: &'c RenderCache,
    /// The key of the picture before each op, and after the last: the input's,
    /// the space and the ops before it.
    before: Vec<NodeKey>,
    /// The latest picture the cache holds, and the op it stands before.
    from: Option<(usize, Arc<Resident>)>,
    /// The op before which this render keeps its picture: the first that
    /// differs from the last render's.
    keep: Option<(usize, NodeKey)>,
}

impl<'c> Cuts<'c> {
    /// `node`'s over `rect`; none without a cache. The ops asked for are kept
    /// for the next render to compare with.
    fn of(node: &GradeOps, cx: &GpuCx<'c>, rect: Rect) -> Result<Option<Cuts<'c>>, PixlError> {
        let Some((cache, under)) = cx.kept else {
            return Ok(None);
        };
        let before = keys_through(cx, cache, rect, &node.space, &node.ops, under)?;
        let asked = made_of(cx, cache, rect, "Grade.asked", cx.field.as_bytes(), &[]);
        let prior = cache
            .state(&asked)
            .and_then(|s| s.downcast::<Vec<NodeKey>>().ok());
        let same = prior.map_or(0, |b| {
            let alike = b.iter().zip(&before).take_while(|(a, b)| a == b).count();
            alike.saturating_sub(1)
        });
        let from = (1..node.ops.len()).rev().find_map(|n| {
            let kept = cache.state(&before[n])?.downcast::<Resident>().ok()?;
            Some((n, kept))
        });
        let done = from.as_ref().map_or(0, |(n, _)| *n);
        let keep = (same > done && same < node.ops.len()).then(|| (same, before[same]));
        let bytes = std::mem::size_of_val(before.as_slice());
        cache.put_state(asked, Arc::new(before.clone()), bytes);
        Ok(Some(Cuts {
            cache,
            before,
            from,
            keep,
        }))
    }
}

/// The key of what `payload` states, made over `rect` from what `under` names.
fn made_of(
    cx: &GpuCx,
    cache: &RenderCache,
    rect: Rect,
    kind: &str,
    payload: &[u8],
    under: &[(usize, NodeKey)],
) -> NodeKey {
    let outside = cache.outside(&json_strings(payload), cx.plan.resources);
    NodeKey::of(
        kind,
        payload,
        &outside,
        under,
        Some(rect),
        cx.plan.scale,
        cx.plan.span,
        None,
        cx.session.id,
        None,
    )
}

/// The key of the picture before each of `ops`, run in `space` on the picture
/// under `under`, and after the last.
fn keys_through(
    cx: &GpuCx,
    cache: &RenderCache,
    rect: Rect,
    space: &GradeSpace,
    ops: &[GradeOp],
    under: NodeKey,
) -> Result<Vec<NodeKey>, PixlError> {
    let json = |v: serde_json::Result<Vec<u8>>| {
        v.map_err(|e| PixlError::invariant(cx.field, format!("the grade as JSON: {e}")))
    };
    let key = |kind: &str, payload: Vec<u8>, under: NodeKey| {
        made_of(cx, cache, rect, kind, &payload, &[(0, under)])
    };
    let mut last = key("Grade.space", json(serde_json::to_vec(space))?, under);
    let mut before = vec![last];
    for op in ops {
        last = key("Grade.op", json(serde_json::to_vec(op))?, last);
        before.push(last);
    }
    Ok(before)
}

fn is_dehaze(op: &GradeOp) -> bool {
    matches!(op, GradeOp::Dehaze(_))
}

/// One program's lines as the report of one stage.
fn report_of(stage: &StagePlan, ops: Vec<String>) -> GradeReport {
    GradeReport {
        layers: vec![GradeLayerReport {
            name: String::new(),
            applied: true,
            opacity: 1.0,
            blend: String::new(),
            mask: None,
            masks: Vec::new(),
            stages: vec![GradeStageReport {
                space: stage_name(stage),
                ops,
            }],
            layer_ms: 0,
        }],
        clamped_samples: ClampedSamples::NotCounted,
        qualifier_coverage: Vec::new(),
        guarded_pixels: None,
        grade_ms: 0,
    }
}

/// A stage, planned and as the caller wrote it (whose masks are the groups'),
/// its path, and the moves into its space and back.
struct Stage<'s> {
    plan: &'s StagePlan,
    stated: &'s GradeStage,
    field: String,
    moves: Option<[AnalyticParts; 2]>,
}

impl<'s> Stage<'s> {
    fn of(
        plan: &'s StagePlan,
        stated: &'s GradeStage,
        field: String,
    ) -> Result<Stage<'s>, PixlError> {
        Ok(Stage {
            moves: Planner::moves(plan, &field)?,
            plan,
            stated,
            field,
        })
    }

    fn at(&self, op: usize) -> String {
        format!("{}.ops[{op}]", self.field)
    }
}

/// A stage part-way: where its picture stands and where it goes, and the ops
/// planned since the last step.
struct Run<'a> {
    from: Buf,
    on: Buf,
    planner: Planner<'a>,
    lines: Vec<String>,
}

/// How a picture is mixed over another.
struct Mix<'b> {
    blend: &'b Blend,
    opacity: f32,
    mask: Option<Buf>,
}

/// The `layer_mix` dispatch of `m`, `frame` the one `Dissolve` counts in.
fn mix_step(
    colour: ColourState,
    frame: Rect,
    under: Option<Buf>,
    over: Buf,
    dst: Buf,
    m: Mix,
) -> Result<Result<KernelStep, String>, PixlError> {
    let fields = match blend_fields(LAYER_MIX.pack(), m.blend, false, colour, m.opacity)? {
        Ok(fields) => fields,
        Err(why) => return Ok(Err(why)),
    };
    let fields = fields
        .u("dissolve", u32::from(m.blend.mode == BlendMode::Dissolve))
        .v3(
            "frame",
            [frame.x as f32, frame.y as f32, frame.width as f32],
        )
        .u("under_in_place", u32::from(under.is_none()));
    step(&LAYER_MIX, dst, [under, Some(over), m.mask], fields).map(Ok)
}

pub(crate) fn layer_mix(node: &LayerMix, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (under, _, ch, alpha, colour) = cx.image(0)?;
    let (over, _, over_ch, _, _) = cx.image(1)?;
    let Some(frame) = cx.plan.extent else {
        return Err(PixlError::invariant(cx.field, "no frame to mix in"));
    };
    if over_ch != ch {
        return Err(PixlError::invalid(
            "inputs",
            "under and over have different channel counts; make both grey or both RGB",
        ));
    }
    let mask = coverage_buf(cx)?;
    if ch != 3 {
        return Ok(GpuKernel::none(
            "the layer mix kernel takes RGB; this image is grey",
        ));
    }
    let by = Mix {
        blend: &node.blend,
        opacity: node.opacity,
        mask,
    };
    let under = Some(Buf::Input(under));
    Ok(
        match mix_step(colour, frame, under, Buf::Input(over), Buf::Output, by)? {
            Ok(step) => GpuWork::one(
                Layout::Image {
                    channels: ch,
                    alpha,
                    colour,
                    basis: Basis::WORKING,
                },
                step,
            ),
            Err(why) => GpuKernel::none(why),
        },
    )
}

impl<'a> Grading<'a, '_> {
    fn buffer(&mut self, shape: Shape) -> Buf {
        self.work.buffers.push(shape);
        Buf::Work(self.work.buffers.len() - 1)
    }

    fn grade(&mut self, from: Buf, on: Buf, program: Program, report: GradeReport) {
        self.work.steps.push(Step::Grade(GradeStep {
            from,
            on,
            parity: program.parity(),
            program,
            report,
        }));
    }

    /// `over` mixed over `under` into `dst`, or over `dst` itself.
    fn mix(&mut self, under: Option<Buf>, over: Buf, dst: Buf, m: Mix) -> Result<(), PixlError> {
        let Layout::Image { colour, .. } = self.shape.layout else {
            return Err(PixlError::invariant(self.cx.field, "a graded plane"));
        };
        let step = mix_step(colour, self.frame, under, over, dst, m)?
            .map_err(|why| PixlError::invalid("blend", why))?;
        self.work.steps.push(Step::Kernel(step));
        Ok(())
    }

    fn planner(&self) -> Result<Planner<'a>, PixlError> {
        Planner::new(self.window, self.held)
    }

    /// `s` run from the picture in `from` on `on` (the same buffer, in
    /// place).
    fn stage(
        &mut self,
        from: Buf,
        on: Buf,
        s: &Stage,
        before: Option<(&'a RenderCache, &[NodeKey])>,
    ) -> Result<(), PixlError> {
        let mut run = self.enter(from, on, s)?;
        for i in 0..s.plan.ops.len() {
            self.cut_at(&mut run, s, i)?;
            run.planner.light = before.map(|(cache, keys)| (cache, keys[i]));
            self.op(&mut run, s, i)?;
        }
        self.leave(run, s)
    }

    /// Before op `i`: the steps so far replaced by the picture an earlier
    /// render kept there (their lines stay), or the picture there kept for the
    /// next render. Neither where a step so far pauses or counts: its line and
    /// its measurement come only from running it.
    fn cut_at(&mut self, run: &mut Run<'a>, s: &Stage, i: usize) -> Result<(), PixlError> {
        let Some(cuts) = &self.cuts else {
            return Ok(());
        };
        let from = cuts.from.as_ref().filter(|(at, _)| *at == i);
        let from = from.map(|(_, kept)| kept.clone());
        let keep = cuts.keep.filter(|(at, _)| *at == i).map(|(_, key)| key);
        if from.is_none() && keep.is_none() {
            return Ok(());
        }
        self.flush(run, s)?;
        let said: Option<Vec<String>> = self
            .work
            .steps
            .iter()
            .map(|step| match step {
                Step::Grade(g) => (g.program.reads.is_empty() && g.program.tallies.is_empty())
                    .then(|| lines(&g.report).join("; ")),
                Step::Line(line) => Some(line.clone()),
                Step::Kernel(_) | Step::Write(..) => Some(String::new()),
                Step::Draw(_)
                | Step::Stamp(_)
                | Step::Path(_)
                | Step::Host(_)
                | Step::Keep(..)
                | Step::Stow(..) => None,
            })
            .collect();
        let Some(said) = said else {
            return Ok(());
        };
        // Pixel ops alone cost the one pass that copying their result would.
        let reads_past = |step: &Step| match step {
            Step::Grade(g) => g.parity != ParityClass::Pointwise,
            Step::Kernel(_) => true,
            Step::Draw(_)
            | Step::Stamp(_)
            | Step::Path(_)
            | Step::Host(_)
            | Step::Line(_)
            | Step::Write(..)
            | Step::Keep(..)
            | Step::Stow(..) => false,
        };
        if let Some(kept) = from {
            let said = said.into_iter().filter(|line| !line.is_empty());
            self.work.steps = said.map(Step::Line).collect();
            let resumed = format!("the first {i} op(s) from the picture the cache kept");
            self.work.steps.push(Step::Line(resumed));
            let lay = cut(Buf::Held(kept), run.on.clone())?;
            self.work.steps.push(Step::Kernel(lay));
        } else if let Some(key) = keep
            && self.work.steps.iter().any(reads_past)
        {
            let save = self.buffer(self.shape);
            let copy = cut(run.on.clone(), save.clone())?;
            self.work.steps.push(Step::Kernel(copy));
            self.work.steps.push(Step::Keep(save, key));
        }
        Ok(())
    }

    fn enter(&self, from: Buf, on: Buf, s: &Stage) -> Result<Run<'a>, PixlError> {
        let mut planner = self.planner()?;
        if let Some([enter, _]) = &s.moves {
            planner.stage_move(enter)?;
        }
        Ok(Run {
            from,
            on,
            planner,
            lines: Vec::new(),
        })
    }

    fn leave(&mut self, mut run: Run<'a>, s: &Stage) -> Result<(), PixlError> {
        if let Some([_, leave]) = &s.moves {
            run.planner.stage_move(leave)?;
        }
        self.flush(&mut run, s)
    }

    /// What `run` has planned, as a step: its picture is in `run.on` after.
    fn flush<'r>(&mut self, run: &mut Run<'r>, s: &Stage) -> Result<(), PixlError>
    where
        'a: 'r,
    {
        let next = Planner::new(run.planner.window, self.held)?;
        let planned = std::mem::replace(&mut run.planner, next);
        let from = std::mem::replace(&mut run.from, run.on.clone());
        let report = report_of(s.plan, std::mem::take(&mut run.lines));
        self.grade(from, run.on.clone(), planned.done(), report);
        Ok(())
    }

    /// Op `i` of the stage: planned into `run`, or a masked group's steps.
    fn op(&mut self, run: &mut Run<'a>, s: &Stage, i: usize) -> Result<(), PixlError> {
        let at = s.at(i);
        let op = &s.plan.ops[i];
        let PlannedOp::Masked { mask, opacity, ops } = op else {
            return run.planner.op(op, s.plan, &at, (0, 0), &mut run.lines);
        };
        // Read before the mask's steps start the planner anew.
        let under = run.planner.light;
        let plane = self.group_mask(run, s, i)?;
        // The CPU's rectangle (`MaskPlan::work_rect`), over the shapes' own
        // bounds: the plane's support is on the device, too late to size by.
        // The group runs on that part alone; `None`, the whole picture.
        let window = self.window;
        let part = mask.work_rect(
            mask.marks(window),
            grade_run::group_reach(ops, &at, self.held.given),
            window.width,
            window.height,
        );
        let (window, shape) = match part {
            Some(r) => {
                let rect = Rect::new(
                    self.shape.rect.x + i64::from(r.x),
                    self.shape.rect.y + i64::from(r.y),
                    r.width,
                    r.height,
                );
                (window.sub(r), Shape { rect, ..self.shape })
            }
            None => (*window, self.shape),
        };
        let GradeOp::Masked { ops: stated, .. } = &s.stated.ops[i] else {
            return Err(PixlError::invariant(
                self.cx.field,
                "a group planned from no group",
            ));
        };
        let space = &s.stated.space;
        let before = under
            .filter(|_| holds(stated, is_dehaze))
            .map(|(cache, under)| {
                let keys = keys_through(self.cx, cache, self.shape.rect, space, stated, under);
                keys.map(|keys| (cache, keys))
            })
            .transpose()?;
        let over = self.buffer(shape);
        let from = match part {
            Some(_) => {
                let lay = cut(run.on.clone(), over.clone())?;
                self.work.steps.push(Step::Kernel(lay));
                over.clone()
            }
            None => run.on.clone(),
        };
        let mut inner = Run {
            from,
            on: over.clone(),
            planner: Planner::new(&window, self.held)?,
            lines: vec![format!("masked, opacity {opacity:.2}")],
        };
        for (k, op) in ops.iter().enumerate() {
            let at = format!("{at}.ops[{k}]");
            inner.planner.light = before.as_ref().map(|(cache, keys)| (*cache, keys[k]));
            inner
                .planner
                .op(op, s.plan, &at, (0, 0), &mut inner.lines)?;
        }
        self.flush(&mut inner, s)?;
        let through = Mix {
            blend: &Blend::NORMAL,
            opacity: *opacity,
            mask: Some(plane),
        };
        self.mix(None, over, run.on.clone(), through)
    }

    /// The coverage of the masked group at op `i`, on the picture as the ops
    /// before it left it.
    fn group_mask(&mut self, run: &mut Run<'a>, s: &Stage, i: usize) -> Result<Buf, PixlError> {
        let GradeOp::Masked { mask, .. } = &s.stated.ops[i] else {
            return Err(PixlError::invariant(
                self.cx.field,
                "a group planned from no group",
            ));
        };
        self.flush(run, s)?;
        let seen = match &s.moves {
            // Its keys read the working space.
            Some([_, leave]) if mask.keys_pixels() => {
                let mut left = self.planner()?;
                left.stage_move(leave)?;
                let seen = self.buffer(self.shape);
                let idle = report_of(s.plan, Vec::new());
                self.grade(run.on.clone(), seen.clone(), left.done(), idle);
                seen
            }
            Some(_) | None => run.on.clone(),
        };
        self.mask(mask, seen, &format!("{}.mask", s.at(i)))
    }

    /// The plane `want` names inside `layer`, whose stages run on the picture
    /// in `given` as far as it (`grade_run`'s probe: groups and qualifiers
    /// counted in the order they run, a group's own in their place).
    fn probe(
        &mut self,
        given: Buf,
        layer: &LayerPlan,
        stated: &GradeLayer,
        want: LayerPlane,
    ) -> Result<Buf, PixlError> {
        let on = self.buffer(self.shape);
        let mut from = given;
        let (mut groups, mut qualifiers) = (0, 0);
        for (si, (plan, stated)) in layer.stages.iter().zip(&stated.stages).enumerate() {
            let s = Stage::of(plan, stated, format!("stages[{si}]"))?;
            let mut run = self.enter(std::mem::replace(&mut from, on.clone()), on.clone(), &s)?;
            for (i, op) in plan.ops.iter().enumerate() {
                let inside = qualifiers_in(std::slice::from_ref(op));
                match want {
                    LayerPlane::Group { group } if matches!(op, PlannedOp::Masked { .. }) => {
                        if group == groups {
                            return self.group_mask(&mut run, &s, i);
                        }
                        groups += 1;
                    }
                    LayerPlane::Qualifier { qualifier } if qualifier - qualifiers < inside => {
                        self.flush(&mut run, &s)?;
                        return self.key(on, plan, op, &s.at(i), qualifier - qualifiers);
                    }
                    LayerPlane::Group { .. } | LayerPlane::Qualifier { .. } => {}
                }
                qualifiers += inside;
                self.op(&mut run, &s, i)?;
            }
            self.leave(run, &s)?;
        }
        Err(PixlError::invalid("plane", "the layer holds no such plane"))
    }

    /// The key of the `skip`-th qualifier in `op` (a qualifier, or a group
    /// that holds it), its ops before it run in place on `on`.
    fn key(
        &mut self,
        on: Buf,
        stage: &StagePlan,
        op: &PlannedOp,
        field: &str,
        mut skip: u32,
    ) -> Result<Buf, PixlError> {
        let mut planner = self.planner()?;
        let ops = match op {
            PlannedOp::Masked { ops, .. } => ops.as_slice(),
            one => std::slice::from_ref(one),
        };
        for (k, op) in ops.iter().enumerate() {
            let plain = match op {
                PlannedOp::Smoothed { op, .. } => op.as_ref(),
                op => op,
            };
            match plain {
                PlannedOp::Qualifier { key, .. } if skip == 0 => {
                    planner.shown_key(key, stage.luma)?;
                    self.grade(
                        on.clone(),
                        on.clone(),
                        planner.done(),
                        report_of(stage, Vec::new()),
                    );
                    return Ok(on);
                }
                PlannedOp::Qualifier { .. } => skip -= 1,
                _ => {}
            }
            let at = format!("{field}.ops[{k}]");
            planner.op(op, stage, &at, (0, 0), &mut Vec::new())?;
        }
        Err(PixlError::invariant(
            self.cx.field,
            "a group with no such qualifier",
        ))
    }

    /// `mask`'s plane, read off the working-space picture in `seen`: its
    /// nodes, each by its own packer, their buffers beside this work's.
    fn mask(&mut self, mask: &Mask, seen: Buf, field: &str) -> Result<Buf, PixlError> {
        let within = |e| match e {
            PixlError::InvalidRequest { field: f, detail } => PixlError::InvalidRequest {
                field: format!("{field}{}", f.strip_prefix("mask").unwrap_or(&f)),
                detail,
            },
            other => other,
        };
        let source = Uid(0);
        let mut nodes = Vec::new();
        let last = crate::graph::lower::masks::mask_to_nodes(mask, source, source, &mut nodes)
            .map_err(within)?;
        let mut made = HashMap::from([(source, (seen, self.shape))]);
        let missing = || PixlError::invariant(field, "a mask's node reads one that is not there");
        for node in &nodes {
            let op = node.kind.op(&HashMap::new(), field)?;
            let ports = op.ports();
            let mut inputs = Vec::with_capacity(node.inputs.len());
            for input in &node.inputs {
                let port = ports
                    .iter()
                    .position(|p| p.name == input.port)
                    .ok_or_else(missing)?;
                let (buf, shape) = made.get(&input.from).ok_or_else(missing)?;
                inputs.push((port, buf.clone(), *shape));
            }
            let known: Few<PlanIn> = inputs
                .iter()
                .map(|(port, ..)| PlanIn {
                    port: *port,
                    extent: Some(self.frame),
                    value: None,
                })
                .collect();
            let cx = GpuCx {
                plan: PlanCx {
                    inputs: &known,
                    extent: Some(self.frame),
                    ..self.cx.plan
                },
                field,
                out: self.shape.rect,
                inputs: inputs.iter().map(|(port, _, s)| (*port, *s)).collect(),
                ..*self.cx
            };
            let output = match op.identity(&cx.plan) {
                Some(port) => inputs
                    .iter()
                    .find(|(p, ..)| *p == port)
                    .map(|(_, buf, shape)| (buf.clone(), *shape))
                    .ok_or_else(missing)?,
                None => match node.kind.gpu(&cx).map_err(within)? {
                    GpuKernel::Work(work) => self.inline(work, &inputs)?,
                    GpuKernel::None(why) => return Err(PixlError::invalid(field, why.0)),
                },
            };
            made.insert(node.uid, output);
        }
        made.remove(&last).map(|(buf, _)| buf).ok_or_else(missing)
    }

    /// Another node's work as steps of this one's; where its output stands.
    fn inline(
        &mut self,
        work: GpuWork,
        inputs: &[(usize, Buf, Shape)],
    ) -> Result<(Buf, Shape), PixlError> {
        if work.count.is_some() {
            return Err(PixlError::invariant(
                self.cx.field,
                "a mask's node that counts",
            ));
        }
        let shape = Shape {
            rect: self.shape.rect,
            layout: work.output,
        };
        // Nothing done to the input it lies on is that input.
        if let (Some(k), true) = (work.onto, work.steps.is_empty())
            && inputs[k].2 == shape
        {
            return Ok((inputs[k].1.clone(), shape));
        }
        let out = self.buffer(shape);
        let (buffers, uploads) = (self.work.buffers.len(), self.work.uploads.len());
        self.work.buffers.extend(work.buffers);
        self.work.uploads.extend(work.uploads);
        self.work.scratch = self.work.scratch.max(work.scratch);
        let here = |b: Buf| match b {
            Buf::Output => out.clone(),
            Buf::Work(k) => Buf::Work(buffers + k),
            Buf::Upload(k) => Buf::Upload(uploads + k),
            Buf::Input(k) => inputs[k].1.clone(),
            Buf::Frame(f) => Buf::Frame(f),
            Buf::Held(r) => Buf::Held(r),
        };
        self.work
            .steps
            .extend(work.steps.into_iter().map(|s| match s {
                Step::Kernel(k) => Step::Kernel(KernelStep {
                    dst: here(k.dst),
                    sources: k.sources.map(|s| s.map(here)),
                    ..k
                }),
                Step::Grade(g) => Step::Grade(GradeStep {
                    from: here(g.from),
                    on: here(g.on),
                    ..g
                }),
                Step::Host(h) => Step::Host(HostStep {
                    from: h.from.into_iter().map(here).collect(),
                    to: here(h.to),
                    ..h
                }),
                // Only the plan makes one, and none is composed here.
                Step::Stamp(s) => Step::Stamp(StampStep {
                    from: here(s.from),
                    mask: s.mask.map(here),
                    ..s
                }),
                Step::Path(s) => Step::Path(s),
                Step::Draw(d) => Step::Draw(DrawStep {
                    view: here(d.view),
                    ..d
                }),
                Step::Line(line) => Step::Line(line),
                Step::Write(b, at, words) => Step::Write(here(b), at, words),
                Step::Keep(b, key) => Step::Keep(here(b), key),
                Step::Stow(b, key) => Step::Stow(here(b), key),
            }));
        Ok((out, shape))
    }

    /// The layer's own result over the picture in `given`, on `on`: its stages,
    /// then its blend, opacity and mask (which reads what the layer was given).
    fn layer(
        &mut self,
        given: Buf,
        on: Buf,
        layer: &LayerPlan,
        stated: &GradeLayer,
        field: &str,
    ) -> Result<(), PixlError> {
        let mixed = layer.needs_input();
        let (mut from, result) = match mixed {
            true => (given.clone(), self.buffer(self.shape)),
            false => (given.clone(), on.clone()),
        };
        // What stands under the next stage, for the light a Dehaze keeps: only
        // where the layer holds one, and the key is the graded picture's (port
        // 0 read first).
        let keyed = stated.stages.iter().any(|s| holds(&s.ops, is_dehaze))
            && self.cx.inputs.first().is_some_and(|(port, _)| *port == 0);
        let mut under = self.cx.kept.filter(|_| keyed);
        for (si, (stage, said)) in layer.stages.iter().zip(&stated.stages).enumerate() {
            let from = std::mem::replace(&mut from, result.clone());
            let s = Stage::of(stage, said, format!("{field}.stages[{si}]"))?;
            // A `GradeOps`'s one stage is keyed already, for its cuts.
            let before = match &self.cuts {
                Some(cuts) => Some((cuts.cache, cuts.before.clone())),
                None => under
                    .map(|(cache, under)| {
                        let rect = self.shape.rect;
                        let keys =
                            keys_through(self.cx, cache, rect, &said.space, &said.ops, under);
                        keys.map(|keys| (cache, keys))
                    })
                    .transpose()?,
            };
            under = before
                .as_ref()
                .and_then(|(cache, keys)| keys.last().map(|key| (*cache, *key)));
            let before = before
                .as_ref()
                .map(|(cache, keys)| (*cache, keys.as_slice()));
            self.stage(from, result.clone(), &s, before)?;
        }
        if !mixed {
            return Ok(());
        }
        let mask = match &stated.mask {
            Some(m) => Some(self.mask(m, given.clone(), &format!("{field}.mask"))?),
            None => None,
        };
        let by = Mix {
            blend: &stated.blend,
            opacity: layer.opacity,
            mask,
        };
        self.mix(Some(given), result, on, by)
    }
}

/// The node's picture on port 0 through `grade` (paths under `root`), the work
/// `then` finishes: a refusal by a field is the node's reason for no kernel.
fn graded(
    cx: &GpuCx,
    grade: &Grade,
    root: &str,
    named: fn(PixlError) -> PixlError,
    then: impl FnOnce(&mut Grading, Buf, &GradePlan) -> Result<(), PixlError>,
) -> Result<GpuKernel, PixlError> {
    let (k, shape, ch, _, colour) = cx.image(0)?;
    let Some(frame) = cx.plan.extent else {
        return Err(PixlError::invariant(cx.field, "no frame to grade"));
    };
    if ch != 3 {
        return Ok(GpuKernel::none(
            "the grade's kernels take RGB; this image is grey",
        ));
    }
    grade.validate(Some(ch)).map_err(named)?;
    let plan = grade_run::plan_at(
        grade,
        root,
        false,
        hdr_scale(&colour),
        frame.width,
        frame.height,
        crate::limits::Cap::new(cx.plan.limits, root),
        cx.cache.map(|c| (&**c, cx.plan.resources)),
    )
    .map_err(named)?;
    let held = HeldCtx {
        threads: cx.threads,
        estimates: spatial::estimates(cx, grade)?,
        ..HeldCtx::off()
    };
    let window = window_of(frame, shape.rect);
    let mut g = Grading {
        cx,
        held: &held,
        frame,
        window: &window,
        shape,
        cuts: None,
        // A grade mixes colour: the channels are the working space's after it.
        work: GpuWork::of(match cut_layout(shape, cx.out) {
            Layout::Image {
                channels,
                alpha,
                colour,
                ..
            } => Layout::Image {
                channels,
                alpha,
                colour,
                basis: Basis::WORKING,
            },
            other @ (Layout::Plane { .. } | Layout::Bytes { .. }) => other,
        }),
    };
    match then(&mut g, Buf::Input(k), &plan).map_err(named) {
        Ok(()) => Ok(GpuKernel::Work(g.work)),
        Err(PixlError::InvalidRequest { field, detail }) => {
            Ok(GpuKernel::none(format!("{field}: {detail}")))
        }
        Err(e) => Err(e),
    }
}

pub(crate) fn grade_ops(node: &GradeOps, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let grade = node.grade();
    graded(cx, &grade, "grade", renamed, |g, given, plan| {
        g.cuts = Cuts::of(node, g.cx, g.shape.rect)?;
        let whole = g.shape.rect == cx.out;
        let on = match whole {
            true => Buf::Output,
            false => g.buffer(g.shape),
        };
        for (layer, stated) in plan.layers.iter().zip(&grade.layers) {
            g.layer(given.clone(), on.clone(), layer, stated, "grade.layers[0]")?;
        }
        if !whole {
            g.work.steps.push(Step::Kernel(cut(on, Buf::Output)?));
        }
        Ok(())
    })
}

pub(crate) fn adjustment(node: &Adjustment, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let mask = cx.plane(1).ok().map(|(k, _)| Buf::Input(k));
    let grade = Grade {
        layers: vec![node.layer.clone()],
    };
    graded(
        cx,
        &grade,
        "layer",
        |e| e,
        |g, given, plan| {
            let mut over = given.clone();
            for layer in plan.layers.iter().filter(|l| l.runs()) {
                over = g.buffer(g.shape);
                g.layer(given.clone(), over.clone(), layer, &node.layer, "layer")?;
            }
            let by = Mix {
                blend: &node.blend,
                opacity: node.opacity,
                mask,
            };
            g.mix(Some(given), over, Buf::Output, by)
        },
    )
}

pub(crate) fn grade_probe(node: &GradeProbe, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let grade = node.grade();
    graded(cx, &grade, "grade", grade_probe::named, |g, given, plan| {
        g.work.output = Layout::Plane {
            role: match node.plane {
                LayerPlane::Group { .. } => PlaneRole::Coverage,
                LayerPlane::Qualifier { .. } => PlaneRole::Key,
            },
        };
        let (Some(layer), Some(stated)) = (plan.layers.first(), grade.layers.first()) else {
            return Err(PixlError::invariant(cx.field, "no layer to probe"));
        };
        let plane = g.probe(given, layer, stated, node.plane)?;
        // A key stands in every channel of its picture; a cut to a plane
        // takes the first.
        g.work.steps.push(Step::Kernel(cut(plane, Buf::Output)?));
        Ok(())
    })
}
