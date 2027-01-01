//! A grade's program (`Program`): its stages entered and left, its ops as
//! kernels in order, the scratch and the counters they take. `Planner` plans
//! one op after another; the ops that read past a pixel are `spatial.rs`'s.

use std::sync::OnceLock;

use sha2::{Digest, Sha256};

use super::spec::{self, Pack};
use super::{
    COUNTER_WORDS, HeldCtx, Kernel, Program, SPARE_COUNTERS, Step, Tally, dehaze, dehaze_read,
    effects, laplacian, spatial, spline_words, tone_words, with_count,
};
use crate::color::detail;
use crate::color::grade::Primary;
use crate::color::grade_run::{
    PlannedBase, PlannedOp, StagePlan, density_line, held_dehaze, perceptual_line, pointwise_line,
};
use crate::error::PixlError;
use crate::framing::Window;
use crate::graph::{NodeKey, RenderCache};

/// A program as it is planned over `window`.
pub(super) struct Planner<'a> {
    pub window: &'a Window,
    pub pixels: u32,
    pub held: &'a HeldCtx<'a>,
    pub program: Program,
    /// The caller's cache and the key of the picture before the op being
    /// planned, where a Dehaze's measured light is kept.
    pub light: Option<(&'a RenderCache, NodeKey)>,
}

/// Where an op's line stands in the report: its layer and its stage.
pub(super) type Place = (usize, usize);

/// Primary's fields, for `stage`'s weights.
pub(super) fn primary_fields(p: &Primary, luma: [f32; 3]) -> Pack {
    let gamma = p.gamma.as_array();
    spec::PRIMARY
        .pack()
        .f("exposure_gain", 2f32.powf(p.exposure))
        .f("exposure", p.exposure)
        .v3("lift", p.lift.as_array())
        .v3("gain", p.gain.as_array())
        .v3("gamma", gamma)
        .v3("inverse_gamma", gamma.map(|g| 1.0 / g))
        .f("contrast", p.contrast)
        .f("pivot", p.contrast_pivot)
        .f("saturation", p.saturation)
        .f("hue_shift", p.hue_shift)
        .u("hue_on", u32::from(p.hue_shift.rem_euclid(360.0) != 0.0))
        .v3("luma", luma)
}

impl<'a> Planner<'a> {
    pub(super) fn new(window: &'a Window, held: &'a HeldCtx<'a>) -> Result<Planner<'a>, PixlError> {
        let pixels = window.width.checked_mul(window.height).ok_or_else(|| {
            PixlError::invalid(
                "region",
                "the render's rectangle has more pixels than a GPU dispatch counts",
            )
        })?;
        Ok(Planner {
            window,
            pixels,
            held,
            program: Program {
                // A counted op's own counters: after the local Laplacian's two.
                counters: SPARE_COUNTERS + 2,
                ..Program::steps(Vec::new())
            },
            light: None,
        })
    }

    pub(super) fn push(&mut self, kernel: Kernel, words: Vec<u32>) {
        self.program.steps.push(Step { kernel, words });
    }

    /// The way into `stage`'s space and back, for [`Planner::stage_move`].
    pub(super) fn moves(
        stage: &StagePlan,
        field: &str,
    ) -> Result<Option<[crate::color::cms::AnalyticParts; 2]>, PixlError> {
        match (&stage.moves, stage.hdr) {
            (None, None) => Ok(None),
            (Some(_), _) | (None, Some(_)) => stage.device_moves().map(Some).ok_or_else(|| {
                PixlError::invalid(
                    &format!("{field}.space"),
                    "a stage in a profile's space moves through Little CMS, which has no GPU kernel; name a space PIXL defines, or run this node on the CPU (Placement::PerNode)",
                )
            }),
        }
    }

    pub(super) fn stage_move(
        &mut self,
        m: &crate::color::cms::AnalyticParts,
    ) -> Result<(), PixlError> {
        let words = with_count(self.pixels, spec::SPACE_MOVE.pack().moved("move", m))?;
        self.push(Kernel::SpaceMove, words);
        Ok(())
    }

    /// One op, `field` its path, its line (or lines) pushed to `lines`.
    pub(super) fn op(
        &mut self,
        op: &PlannedOp,
        stage: &StagePlan,
        field: &str,
        place: Place,
        lines: &mut Vec<String>,
    ) -> Result<(), PixlError> {
        let luma = stage.luma;
        let at = (place.0, place.1, lines.len());
        let pixels = self.pixels;
        let mut own_line = None;
        let mut effect = None;
        let stage_cx = effects::Stage {
            window: self.window,
            pixels: self.pixels,
            plan: stage,
            field: field.to_string(),
        };
        let op_step = |kernel: Kernel, fields: spec::Pack| -> Result<Option<Step>, PixlError> {
            Ok(Some(Step {
                kernel,
                words: with_count(pixels, fields)?,
            }))
        };
        let count = |n: usize, at: &str| {
            u32::try_from(n).map_err(|_| {
                PixlError::invalid(
                    &format!("{field}{at}"),
                    "more entries than a GPU word counts",
                )
            })
        };
        let step = match op {
            // Smoothing at a strength above 0 (at 0 the op is planned as
            // itself).
            PlannedOp::Smoothed { op, plan } => {
                return self.smoothed(op, plan, stage, field, place, lines);
            }
            PlannedOp::Primary(p) if p.is_identity() => None,
            PlannedOp::Primary(p) => op_step(Kernel::Primary, primary_fields(p, luma))?,
            PlannedOp::Tone(t, _) if t.is_identity() => None,
            PlannedOp::Tone(t, Some(PlannedBase::Guided { radius_px, epsilon })) => {
                own_line = Some(self.tone_on_guided(t, *radius_px, *epsilon, luma, field)?);
                None
            }
            PlannedOp::Tone(
                t,
                Some(PlannedBase::LocalLaplacian {
                    depth,
                    sigma,
                    spacing,
                }),
            ) => {
                // The luma, its pyramid and its range now; the
                // levels, the collapse and Tone once the range is
                // read back (Pass 118b).
                let base = laplacian::Layout::of(self.window, *depth);
                self.program
                    .steps
                    .extend(laplacian::before(&base, &luma.map(f32::to_bits)));
                self.program.planes = self.program.planes.max(base.total);
                let w = tone_words(self.pixels, t, luma, Some(base.base()))?;
                // The read replaces this line with the CPU's.
                own_line = Some("tone: weights from a local Laplacian base".to_string());
                self.program.reads.push(laplacian::read(
                    base,
                    self.program.steps.len(),
                    at,
                    *depth,
                    *sigma,
                    *spacing,
                    *t,
                    w,
                ));
                None
            }
            PlannedOp::Tone(t, None) => Some(Step {
                kernel: Kernel::Tone,
                words: tone_words(self.pixels, t, luma, None)?,
            }),
            PlannedOp::HslBands(h) if h.is_identity() => None,
            PlannedOp::HslBands(h) => {
                let bands: Vec<f32> = h
                    .bands()
                    .iter()
                    .flat_map(|b| [b.hue, b.saturation, b.luminance])
                    .collect();
                Some(Step {
                    kernel: Kernel::HslBands,
                    words: with_count(pixels, spec::HSL_BANDS.pack().array("bands", &bands))?,
                })
            }
            PlannedOp::Dehaze(d) if d.amount == 0.0 => {
                own_line = Some("dehaze: amount 0.00, nothing to do".to_string());
                None
            }
            PlannedOp::Dehaze(d) => {
                let luma = stage.luma;
                let r = dehaze::radius_px(d, self.window);
                let slot = self.light.map(|(cache, before)| {
                    let key = NodeKey(
                        Sha256::new()
                            .chain_update(b"dehaze light")
                            .chain_update(before.0)
                            .chain_update((r as u64).to_le_bytes())
                            .finalize()
                            .into(),
                    );
                    spatial::slot::<([f32; 3], String)>(cache, key, 512)
                });
                let known = match self.held.given {
                    Some(h) => {
                        let frame = (self.window.frame_width, self.window.frame_height);
                        Some((held_dehaze(h, field, frame, r, d)?, "held".to_string()))
                    }
                    None => slot
                        .as_deref()
                        .and_then(OnceLock::get)
                        .map(|(a, from)| (*a, format!("{from}, kept from an earlier render"))),
                };
                match known {
                    Some((a, from)) => {
                        let planned = dehaze::plan(d, a, &from, self.window, luma, field)?;
                        self.program.steps.extend(planned.steps);
                        self.program.planes = self.program.planes.max(planned.planes);
                        own_line = Some(planned.line);
                    }
                    None => {
                        self.program.planes =
                            self.program.planes.max(dehaze::planes_for(d, self.window));
                        let mut light = dehaze::light(d, self.window)?;
                        self.program.steps.append(&mut light.steps);
                        self.program.words = self.program.words.max(light.words);
                        self.program.reads.push(dehaze_read(
                            *d,
                            &light,
                            self.program.steps.len(),
                            at,
                            self.window,
                            luma,
                            field.to_string(),
                            self.held,
                            slot,
                        )?);
                        own_line = Some(
                            "dehaze: its light measured at a readback (this line is replaced when it is)"
                                .to_string(),
                        );
                    }
                }
                None
            }
            PlannedOp::WhiteBalance { wb, .. } if wb.is_identity() => None,
            PlannedOp::WhiteBalance { matrix, .. } => op_step(
                Kernel::ChannelMatrix,
                spec::CHANNEL_MATRIX.pack().m3("m", *matrix),
            )?,
            PlannedOp::ChannelMixer(m)
                if *m == crate::color::grade::ChannelMixer::IDENTITY.rows() =>
            {
                None
            }
            PlannedOp::ChannelMixer(m) => op_step(
                Kernel::ChannelMatrix,
                spec::CHANNEL_MATRIX.pack().m3("m", *m),
            )?,
            PlannedOp::GainBalance { op, .. } if op.is_identity() => None,
            PlannedOp::GainBalance { gains, .. } => op_step(
                Kernel::ChannelMatrix,
                spec::CHANNEL_MATRIX.pack().m3(
                    "m",
                    [
                        [gains[0], 0.0, 0.0],
                        [0.0, gains[1], 0.0],
                        [0.0, 0.0, gains[2]],
                    ],
                ),
            )?,
            PlannedOp::Levels(l) if l.is_identity() => None,
            PlannedOp::Levels(l) => op_step(
                Kernel::Levels,
                spec::LEVELS
                    .pack()
                    .f("black", l.black)
                    .f("range", l.white - l.black)
                    .f("inv_gamma", 1.0 / l.gamma),
            )?,
            PlannedOp::Threshold(t) => op_step(
                Kernel::Threshold,
                spec::THRESHOLD.pack().f("level", t.level).v3("luma", luma),
            )?,
            PlannedOp::Posterize(p) => op_step(
                Kernel::Posterize,
                spec::POSTERIZE.pack().f("levels", p.levels as f32),
            )?,
            PlannedOp::GradientMap(g) => {
                let stops: Vec<f32> = g
                    .stops
                    .iter()
                    .flat_map(|s| [s.position, s.colour.r, s.colour.g, s.colour.b])
                    .collect();
                op_step(
                    Kernel::GradientMap,
                    spec::GRADIENT_MAP
                        .pack()
                        .v3("luma", luma)
                        .u("count", count(g.stops.len(), ".stops")?)
                        .array("stops", &stops),
                )?
            }
            PlannedOp::Cdl(c) if c.is_identity() => None,
            PlannedOp::Cdl(c) => op_step(
                Kernel::Cdl,
                spec::CDL
                    .pack()
                    .v3("slope", c.slope.as_array())
                    .v3("offset", c.offset.as_array())
                    .v3("power", c.power.as_array())
                    .f("saturation", c.saturation)
                    .v3("luma", crate::color::grade_run::BT709),
            )?,
            PlannedOp::AddColour { colour, amount, .. } => {
                let add = colour.map(|c| amount * c);
                match *amount != 0.0 && add.iter().any(|&a| a != 0.0) {
                    true => op_step(Kernel::AddColour, spec::ADD_COLOR.pack().v3("add", add))?,
                    false => None,
                }
            }
            PlannedOp::Fill { colour, .. } => {
                op_step(Kernel::Fill, spec::FILL.pack().v3("colour", *colour))?
            }
            PlannedOp::Vibrance(v) if v.is_identity() => None,
            PlannedOp::Vibrance(v) => op_step(
                Kernel::Vibrance,
                spec::VIBRANCE
                    .pack()
                    .f("amount", v.amount)
                    .f("skin", v.skin_protection)
                    .v3("luma", luma),
            )?,
            PlannedOp::LumaPrimary(l) if l.is_identity() => None,
            PlannedOp::LumaPrimary(l) => op_step(
                Kernel::LumaPrimary,
                spec::LUMA_PRIMARY
                    .pack()
                    .f("lift", l.lift)
                    .f("gain", l.gain)
                    .f("gamma", l.gamma)
                    .f("inv_gamma", 1.0 / l.gamma)
                    .f("mix", l.mix)
                    .v3("luma", luma),
            )?,
            PlannedOp::Curves(c) => {
                let order = [
                    &c.master,
                    &c.red,
                    &c.green,
                    &c.blue,
                    &c.luma_vs_saturation,
                    &c.hue_vs_saturation,
                    &c.saturation_vs_saturation,
                    &c.hue_vs_hue,
                    &c.hue_vs_luma,
                ];
                let on = order
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| s.is_some())
                    .fold(0u32, |on, (k, _)| on | 1 << k);
                let splines: Vec<f32> = order
                    .iter()
                    .filter_map(|s| s.as_ref())
                    .map(spline_words)
                    .collect::<Result<Vec<_>, _>>()?
                    .concat();
                match on {
                    0 => None,
                    _ => op_step(
                        Kernel::Curves,
                        spec::CURVES
                            .pack()
                            .u("on", on)
                            .u("refine_on", u32::from(c.refine.is_some()))
                            .f("refine", c.refine.unwrap_or(1.0))
                            .v3("luma", luma)
                            .array("splines", &splines),
                    )?,
                }
            }
            PlannedOp::ParametricCurve(pc) if pc.op.is_identity() => None,
            PlannedOp::ParametricCurve(pc) => op_step(
                Kernel::ParametricCurve,
                spec::PARAMETRIC_CURVE
                    .pack()
                    .array("spline", &spline_words(&pc.spline)?),
            )?,
            PlannedOp::MotionBlur(m) if m.is_identity() => {
                own_line = Some(format!(
                    "motion blur: distance {:.2} px at {:.1}°, nothing to do",
                    m.distance, m.angle_degrees
                ));
                None
            }
            PlannedOp::SelectiveColour(s) if s.is_identity() => None,
            PlannedOp::SelectiveColour(s) => {
                let adjustments: Vec<f32> = s
                    .adjustments
                    .iter()
                    .flat_map(|a| {
                        let [c, m, y, k] = a.deltas();
                        [a.colour.index() as f32, c, m, y, k]
                    })
                    .collect();
                op_step(
                    Kernel::SelectiveColour,
                    spec::SELECTIVE_COLOR
                        .pack()
                        .u("relative", u32::from(s.relative))
                        .u("count", count(s.adjustments.len(), ".adjustments")?)
                        .array("adjustments", &adjustments),
                )?
            }
            PlannedOp::Vignette(v) => {
                effect = Some(effects::vignette(v, &stage_cx, self.program.counters)?);
                None
            }
            PlannedOp::Grain(g) => {
                effect = Some(effects::grain(g, &stage_cx)?);
                None
            }
            PlannedOp::ColourGrade(c) => {
                effect = Some(effects::color_grade(c, &stage_cx)?);
                None
            }
            PlannedOp::LogWheels(w) => {
                effect = Some(effects::log_wheels(w, &stage_cx)?);
                None
            }
            PlannedOp::Lut {
                lut,
                amount,
                out_of_domain,
                name,
            } => {
                effect = Some(effects::lut(
                    lut,
                    name,
                    *amount,
                    *out_of_domain,
                    &stage_cx,
                    self.program.counters,
                )?);
                None
            }
            PlannedOp::Qualifier { key, correction } => {
                own_line = Some(self.qualifier(key, correction, luma, place, lines.len())?);
                None
            }
            PlannedOp::PerceptualHsl(p, h) => {
                let line = |outside| perceptual_line(h, outside);
                own_line = Some(line(0));
                let h = *h;
                self.ictcp(p.device(), stage, (place, lines.len()), move |outside| {
                    perceptual_line(&h, outside)
                })?;
                None
            }
            PlannedOp::Density(_, d) if d.is_identity() => {
                own_line = Some("density: identity, nothing to do".to_string());
                None
            }
            PlannedOp::Density(p, d) => {
                own_line = Some(density_line(d, 0));
                let d = *d;
                self.ictcp(p.device(), stage, (place, lines.len()), move |outside| {
                    density_line(&d, outside)
                })?;
                None
            }
            PlannedOp::Denoise(d) => {
                own_line = Some(self.denoise(d, luma, field, at)?);
                None
            }
            PlannedOp::Sharpen(s) => {
                own_line = Some(self.sharpen(s, luma)?);
                None
            }
            PlannedOp::LocalContrast(lc, _) => {
                own_line = Some(self.local_contrast(lc, stage, field)?);
                None
            }
            PlannedOp::Halation { op, colour, .. } => {
                own_line = Some(self.halation(op, *colour, stage, field)?);
                None
            }
            PlannedOp::Bloom { op, colour, .. } => {
                own_line = Some(self.bloom(op, *colour, stage, field)?);
                None
            }
            PlannedOp::GaussianBlur(g) => {
                self.blur_picture(g.sigma, [0.0, 1.0, 0.0])?;
                own_line = Some(detail::gaussian_blur_line(g));
                None
            }
            PlannedOp::HighPass(h) => {
                self.blur_picture(h.sigma, [1.0, -1.0, 0.5])?;
                own_line = Some(detail::high_pass_line(h));
                None
            }
            PlannedOp::MotionBlur(m) => {
                own_line = Some(self.motion_blur(m)?);
                None
            }
            PlannedOp::Defringe(d, sigma_px) => {
                own_line = Some(self.defringe(d, *sigma_px, luma, (place, lines.len()))?);
                None
            }
            PlannedOp::Masked { .. } => {
                return Err(PixlError::invalid(
                    field,
                    "a masked group runs through its node's own plan (a GradeOps or an Adjustment), not inside one program; run this node on the CPU (Placement::PerNode)",
                ));
            }
        };
        self.program.steps.extend(step);
        match effect {
            None => {}
            Some(effects::Effect::Idle(line)) => own_line = Some(line),
            Some(effects::Effect::Step(step, line)) => {
                own_line = Some(line);
                self.program.steps.push(step);
            }
            Some(effects::Effect::Counted { step, line }) => {
                self.program.steps.push(step);
                self.count(at, move |[n]| line(n));
                own_line = Some(COUNTED.to_string());
            }
        }
        lines.push(own_line.unwrap_or_else(|| pointwise_line(op, 3, luma).unwrap_or_default()));
        Ok(())
    }

    /// `N` counters for the op whose report line stands at `at`, and the line
    /// they make; the first one's number.
    pub(super) fn count<const N: usize>(
        &mut self,
        at: (usize, usize, usize),
        line: impl FnOnce([u64; N]) -> String + Send + 'static,
    ) -> u32 {
        let first = self.program.counters;
        self.program.counters += N as u64;
        self.program.tallies.push(Tally {
            at: first,
            len: N as u64,
            op: at,
            line: Box::new(move |w: &[u32]| {
                line(std::array::from_fn(|k| {
                    u64::from(w.get(k).copied().unwrap_or(0))
                }))
            }),
        });
        first as u32
    }

    /// Another program's work after this one's.
    pub(super) fn append(&mut self, other: Program) {
        let after = self.program.steps.len();
        self.program.steps.extend(other.steps);
        self.program
            .reads
            .extend(other.reads.into_iter().map(|mut r| {
                r.before += after;
                r
            }));
        self.program.tallies.extend(other.tallies);
        self.program.planes = self.program.planes.max(other.planes);
        self.program.words = self.program.words.max(other.words);
        self.program.counters = self.program.counters.max(other.counters);
    }

    pub(super) fn done(mut self) -> Program {
        self.program.counters = self.program.counters.max(COUNTER_WORDS);
        self.program
    }
}

/// The line of an op whose counts are still on the device.
pub(super) const COUNTED: &str = "counted on the device (this line is replaced when it is read)";

/// [`plan_grade_as`] with the request's held measurements: a Dehaze with
/// its light held runs on the device from it; one without lists on the
/// device the pixels the light can be made of, pauses the render to read
/// them back, measures the light on the CPU (the CPU's own arithmetic) and
/// goes on, keeping the light for the report when the render is the whole
/// frame.
#[cfg(test)]
pub(crate) fn plan_grade_held(
    plan: &crate::color::grade_run::GradePlan,
    window: &Window,
    sums: super::GuardSums,
    held: &HeldCtx<'_>,
) -> Result<(Program, crate::color::grade::GradeReport), PixlError> {
    use crate::color::grade::{
        BlendMode, ClampedSamples, GradeLayerReport, GradeReport, GradeStageReport,
    };
    let mut p = Planner::new(window, held)?;
    // The master's guard: the colours marked before the first stage that
    // dispatches anything (a stage that dispatches nothing moves no
    // sample, so marking or stepping around it changes nothing), a step
    // after every stage that does.
    let guard = plan
        .guard
        .as_ref()
        .map(|g| super::guard_words(g, p.pixels, sums));
    let mut marked = false;
    let mut layers = Vec::with_capacity(plan.layers.len());
    for (li, layer) in plan.layers.iter().enumerate() {
        let field = format!("grade.layers[{li}]");
        let mut line = GradeLayerReport {
            name: layer.name.clone(),
            applied: false,
            opacity: layer.opacity,
            blend: layer.blend.description.clone(),
            mask: None,
            masks: Vec::new(),
            stages: Vec::new(),
            layer_ms: 0,
        };
        if !layer.runs() {
            layers.push(line);
            continue;
        }
        for (what, there) in [
            ("mask", layer.mask.is_some()),
            ("opacity", layer.opacity != 1.0),
            ("blend", layer.blend.mode != BlendMode::Normal),
        ] {
            if there {
                return Err(PixlError::invalid(
                    &format!("{field}.{what}"),
                    format!(
                        "a layer's {what} is composited by its node (an Adjustment, or a Composite), not inside one program; run this node on the CPU (Placement::PerNode)"
                    ),
                ));
            }
        }
        for (si, stage) in layer.stages.iter().enumerate() {
            let field = format!("{field}.stages[{si}]");
            // The stage alone, so the marks go before its first step.
            let mut own = Planner::new(window, held)?;
            own.program.counters = p.program.counters;
            let mut lines = Vec::with_capacity(stage.ops.len());
            let moves = Planner::moves(stage, &field)?;
            if let Some([enter, _]) = &moves {
                own.stage_move(enter)?;
            }
            for (oi, op) in stage.ops.iter().enumerate() {
                own.op(
                    op,
                    stage,
                    &format!("{field}.ops[{oi}]"),
                    (li, si),
                    &mut lines,
                )?;
            }
            if let Some([_, leave]) = &moves {
                own.stage_move(leave)?;
            }
            // A read's steps dispatch too, once it has read.
            let dispatches = !own.program.steps.is_empty() || !own.program.reads.is_empty();
            let step = guard.as_ref().filter(|_| dispatches);
            if let (Some(words), false) = (step, marked) {
                p.push(Kernel::GuardMark, words.clone());
                marked = true;
            }
            p.append(own.program);
            if let Some(words) = step {
                p.push(Kernel::GuardStep, words.clone());
            }
            line.stages.push(GradeStageReport {
                space: crate::color::grade_run::stage_name(stage),
                ops: lines,
            });
        }
        line.applied = true;
        layers.push(line);
    }
    let report = GradeReport {
        layers,
        clamped_samples: ClampedSamples::NotCounted,
        qualifier_coverage: Vec::new(),
        // The device counts the pulls.
        guarded_pixels: guard.as_ref().map(|_| 0),
        grade_ms: 0,
    };
    Ok((p.done(), report))
}
