//! The grade on the graph's buffers: a stage's ops as programs run in place, a
//! masked group as its mask's own nodes, its ops on a second picture and a mix
//! through the plane, and a layer mixed over the picture it was given
//! (`GradeOps`, `Adjustment`).

use super::kernels::{
    Basis, Buf, DrawStep, GpuCx, GpuKernel, GpuWork, GradeStep, HostStep, KernelStep, Layout,
    Shape, StampStep, Step, blend_fields, coverage_buf, cut, cut_layout, step,
};
use super::plan::Planner;
use super::spatial;
use super::spec::LAYER_MIX;
use super::{HeldCtx, Program};
use crate::color::cms::AnalyticParts;
use crate::color::grade::{
    Blend, BlendMode, ClampedSamples, Grade, GradeLayer, GradeLayerReport, GradeOp, GradeReport,
    GradeStage, GradeStageReport,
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
use crate::graph::{ColourState, PlanCx, PlanIn, PlaneRole, Rect, Uid};
use std::collections::HashMap;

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
    fn stage(&mut self, from: Buf, on: Buf, s: &Stage) -> Result<(), PixlError> {
        let mut run = self.enter(from, on, s)?;
        for i in 0..s.plan.ops.len() {
            self.op(&mut run, s, i)?;
        }
        self.leave(run, s)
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
    fn flush(&mut self, run: &mut Run<'a>, s: &Stage) -> Result<(), PixlError> {
        let planned = std::mem::replace(&mut run.planner, self.planner()?);
        let from = std::mem::replace(&mut run.from, run.on.clone());
        let report = report_of(s.plan, std::mem::take(&mut run.lines));
        self.grade(from, run.on.clone(), planned.done(), report);
        Ok(())
    }

    /// Op `i` of the stage: planned into `run`, or a masked group's steps.
    fn op(&mut self, run: &mut Run<'a>, s: &Stage, i: usize) -> Result<(), PixlError> {
        let at = s.at(i);
        let op = &s.plan.ops[i];
        let PlannedOp::Masked { opacity, ops, .. } = op else {
            return run.planner.op(op, s.plan, &at, (0, 0), &mut run.lines);
        };
        let plane = self.group_mask(run, s, i)?;
        let over = self.buffer(self.shape);
        let mut inner = Run {
            from: run.on.clone(),
            on: over.clone(),
            planner: self.planner()?,
            lines: vec![format!("masked, opacity {opacity:.2}")],
        };
        for (k, op) in ops.iter().enumerate() {
            let at = format!("{at}.ops[{k}]");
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
            let cx = GpuCx {
                plan: PlanCx {
                    inputs: inputs
                        .iter()
                        .map(|(port, ..)| PlanIn {
                            port: *port,
                            extent: Some(self.frame),
                            value: None,
                        })
                        .collect(),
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
                    mask: s.mask.map(&here),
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
        for (si, (stage, said)) in layer.stages.iter().zip(&stated.stages).enumerate() {
            let from = std::mem::replace(&mut from, result.clone());
            let s = Stage::of(stage, said, format!("{field}.stages[{si}]"))?;
            self.stage(from, result.clone(), &s)?;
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
            plane @ Layout::Plane { .. } => plane,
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
