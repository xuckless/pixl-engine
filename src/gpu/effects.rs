//! The grade ops whose report lines are their own on the GPU (wave 3,
//! group 2): Vignette, Grain, ColourGrade and LogWheels (`effects.wgsl`)
//! and Lut (`lut.wgsl`) as grade-family steps, their lines from the CPU's
//! own line functions. What a line counts (a colour-priority lightening's
//! held pixels, a LUT's samples beyond its domain) is counted into a
//! counter word and read back.

use std::sync::Arc;

use super::spec::{COLOR_GRADE, GRAIN, LOG_WHEELS, LUT, VIGNETTE};
use super::{Kernel, Step, spline_words, with_count};
use crate::color::cms::AnalyticParts;
use crate::color::effects::{
    GrainScale, VIGNETTE_STOPS, VignetteShape, chroma_axes, color_grade_delta,
    color_grade_is_identity, color_grade_line, color_grade_wheels, grain_line, log_wheels_line,
    log_wheels_offsets, vignette_line,
};
use crate::color::grade::{ColourGrade, Grain, GrainResponse, LogWheels, Vignette, VignetteStyle};
use crate::color::grade_run::{Spline, StagePlan, lut_line, with_tones};
use crate::color::lut::{self, Lut, LutKind, OutOfDomain};
use crate::color::pixlrgb;
use crate::error::PixlError;
use crate::framing::Window;

/// The stage an effect runs in.
pub(crate) struct Stage<'a> {
    pub window: &'a Window,
    pub pixels: u32,
    pub plan: &'a StagePlan,
    /// The op's field, for a refusal.
    pub field: String,
}

/// What an effect dispatches and the line it reports.
pub(crate) enum Effect {
    /// At its identity: no step, the CPU's line.
    Idle(String),
    /// One step and its line.
    Step(Step, String),
    /// One step whose line waits for the count it adds to `counter`.
    Counted {
        step: Step,
        line: Box<dyn FnOnce(u64) -> String + Send>,
    },
}

/// The tone an effect's weights read, for `fx_tone`: the stage's luminance
/// clamped, or (`read`) an HDR pipeline's on PQ's scale, the stage left for
/// the working space first. The line says which.
pub(super) struct Tones {
    pub words: [u32; 24],
    pub read: bool,
}

impl Tones {
    pub(super) fn of(stage: &StagePlan, read: bool) -> Result<Tones, PixlError> {
        let (scale, luma, leave) = match stage.tones {
            Some(t) if read => (
                Some(t.words()),
                pixlrgb::luma(),
                stage
                    .device_moves()
                    .map(|[_, leave]| leave)
                    .ok_or_else(|| {
                        PixlError::invariant("grade (gpu)", "a stage with no kernel was planned")
                    })?,
            ),
            Some(_) | None => (None, stage.luma, AnalyticParts::SAME),
        };
        let [white, top] = scale.unwrap_or_default();
        let mut words = [0; 24];
        words[0] = u32::from(scale.is_some());
        words[1..6].copy_from_slice(&[white, top, luma[0], luma[1], luma[2]].map(f32::to_bits));
        words[6..].copy_from_slice(&leave.words());
        Ok(Tones {
            words,
            read: scale.is_some(),
        })
    }
}

impl Stage<'_> {
    fn place(&self, pack: super::spec::Pack) -> super::spec::Pack {
        pack.u("wx", self.window.x)
            .u("wy", self.window.y)
            .u("width", self.window.width)
    }
}

pub(crate) fn vignette(v: &Vignette, st: &Stage, counter: u64) -> Result<Effect, PixlError> {
    if v.amount == 0.0 {
        return Ok(Effect::Idle(
            "vignette: amount 0.00, nothing to do".to_string(),
        ));
    }
    let shape = VignetteShape::new(v, st.window);
    let (style, protect) = match v.style {
        VignetteStyle::Exposure { highlights } => {
            (0, if v.amount < 0.0 { highlights } else { 0.0 })
        }
        VignetteStyle::ColourPriority => (1, 0.0),
        VignetteStyle::PaintOverlay => (2, 0.0),
    };
    let tones = Tones::of(st.plan, protect > 0.0)?;
    let words = with_count(
        st.pixels,
        st.place(VIGNETTE.pack())
            .bits("tones", &tones.words)
            .u("style", style)
            .f("cx", shape.cx)
            .f("cy", shape.cy)
            .f("sin", shape.sin)
            .f("cos", shape.cos)
            .f("p", shape.p)
            .f("sx", shape.sx)
            .f("sy", shape.sy)
            .f("corner", shape.corner)
            .f("start", shape.start)
            .f("feather", shape.width)
            .f("stops", v.amount * VIGNETTE_STOPS)
            .f("protect", protect)
            .f("strength", v.amount.abs())
            .f("target", if v.amount < 0.0 { 0.0 } else { 1.0 })
            .u("counter", counter as u32),
    )?;
    let step = Step {
        kernel: Kernel::Vignette,
        words,
    };
    match (v.style, v.amount > 0.0) {
        (VignetteStyle::ColourPriority, true) => {
            let (v, window) = (*v, *st.window);
            Ok(Effect::Counted {
                step,
                line: Box::new(move |held| {
                    vignette_line(&v, &VignetteShape::new(&v, &window), held)
                }),
            })
        }
        (VignetteStyle::ColourPriority, false)
        | (VignetteStyle::Exposure { .. }, _)
        | (VignetteStyle::PaintOverlay, _) => Ok(Effect::Step(
            step,
            with_tones(vignette_line(v, &shape, 0), st.plan, tones.read),
        )),
    }
}

pub(crate) fn grain(g: &Grain, st: &Stage) -> Result<Effect, PixlError> {
    if g.amount == 0.0 && g.chroma.amount == 0.0 {
        return Ok(Effect::Idle(
            "grain: amount 0.00, chroma 0.00, nothing to do".to_string(),
        ));
    }
    let scale = GrainScale::new(g, st.window);
    let tones = Tones::of(st.plan, true)?;
    let (axis_a, axis_b) = chroma_axes(st.plan.luma);
    let streams: Vec<u32> = scale
        .streams
        .iter()
        .flat_map(|s| [*s as u32, (*s >> 32) as u32])
        .collect();
    let (response_on, response) = match &g.response {
        GrainResponse::Midtones => (0, Vec::new()),
        GrainResponse::Curve(c) => (1, spline_words(&Spline::new(c))?),
    };
    let words = with_count(
        st.pixels,
        st.place(GRAIN.pack())
            .bits("tones", &tones.words)
            .f("wf", scale.wf)
            .f("wc", scale.wc)
            .f("amp", scale.amp)
            .f("camp", scale.camp)
            .f("cell", scale.cell as f32)
            .f("coarse", scale.coarse as f32)
            .f("chroma_cell", scale.chroma_cell as f32)
            .f("chroma_coarse", scale.chroma_coarse as f32)
            .v3("axis_a", axis_a)
            .v3("axis_b", axis_b)
            .bits("streams", &streams)
            .u("response_on", response_on)
            .array("response", &response),
    )?;
    Ok(Effect::Step(
        Step {
            kernel: Kernel::Grain,
            words,
        },
        with_tones(grain_line(g, st.window), st.plan, tones.read),
    ))
}

pub(crate) fn color_grade(c: &ColourGrade, st: &Stage) -> Result<Effect, PixlError> {
    if color_grade_is_identity(c) {
        return Ok(Effect::Idle(
            "colour grade: every wheel at identity, nothing to do".to_string(),
        ));
    }
    let tones = Tones::of(st.plan, true)?;
    let wheels: Vec<f32> = color_grade_wheels(c, 3, st.plan.luma)
        .into_iter()
        .flatten()
        .collect();
    let words = with_count(
        st.pixels,
        COLOR_GRADE
            .pack()
            .bits("tones", &tones.words)
            .array("wheels", &wheels)
            .u("balance_on", u32::from(c.balance != 0.0))
            .f("exponent", (-c.balance).exp2())
            .f("delta", color_grade_delta(c)),
    )?;
    Ok(Effect::Step(
        Step {
            kernel: Kernel::ColourGrade,
            words,
        },
        with_tones(color_grade_line(c), st.plan, tones.read),
    ))
}

pub(crate) fn log_wheels(w: &LogWheels, st: &Stage) -> Result<Effect, PixlError> {
    let line = log_wheels_line(w);
    if w.is_identity() {
        return Ok(Effect::Idle(format!(
            "{line}: every wheel at zero, nothing to do"
        )));
    }
    let [base, shadow, highlight] = log_wheels_offsets(w);
    let words = with_count(
        st.pixels,
        LOG_WHEELS
            .pack()
            .v3("luma", st.plan.luma)
            .v3("base", base)
            .v3("shadow", shadow)
            .v3("highlight", highlight)
            .f("low", w.low_range)
            .f("high", w.high_range)
            .f("transition", w.transition),
    )?;
    Ok(Effect::Step(
        Step {
            kernel: Kernel::LogWheels,
            words,
        },
        line,
    ))
}

pub(crate) fn lut(
    table: &Arc<Lut>,
    name: &str,
    amount: f32,
    ood: OutOfDomain,
    st: &Stage,
    counter: u64,
) -> Result<Effect, PixlError> {
    if amount == 0.0 {
        return Ok(Effect::Idle(format!(
            "{} {name}, amount 0.00 (identity, nothing to do)",
            lut::describe(table)
        )));
    }
    // The CPU's own checks (shape, table length, amount, domain), on no
    // samples.
    let (kind, size) = match table.kind {
        LutKind::Shaper1d { size } => {
            lut::apply_1d(table, &mut [], 3, amount, ood)?;
            (0, size)
        }
        LutKind::Cube3d { size } => {
            lut::apply_3d(table, &mut [], amount, ood)?;
            (1, size)
        }
    };
    let axes = lut::axes_of(table)?;
    let (ood_word, scale) = match ood {
        OutOfDomain::Clamp => (0, [0.0; 3]),
        OutOfDomain::ScaleHeadroom => (1, lut::headroom_scale(table)?),
        OutOfDomain::ExtendSlope => (2, [0.0; 3]),
    };
    let size = u32::try_from(size).map_err(|_| {
        PixlError::invalid(
            &format!("{}.lut", st.field),
            "a table larger than a GPU word counts",
        )
    })?;
    let words = with_count(
        st.pixels,
        LUT.pack()
            .u("kind", kind)
            .u("size", size)
            .f("amount", amount)
            .u("ood", ood_word)
            .v3("min", axes.map(|a| a.0))
            .v3("inv", axes.map(|a| a.1))
            .v3("scale", scale)
            .f("extend_limit", lut::EXTEND_LIMIT)
            .u("counter", counter as u32)
            .array("table", &table.table),
    )?;
    let step = Step {
        kernel: Kernel::Lut,
        words,
    };
    match ood {
        OutOfDomain::Clamp => Ok(Effect::Step(step, lut_line(table, name, amount, ood, 0))),
        OutOfDomain::ScaleHeadroom | OutOfDomain::ExtendSlope => {
            let (table, name) = (table.clone(), name.to_string());
            Ok(Effect::Counted {
                step,
                line: Box::new(move |beyond| lut_line(&table, &name, amount, ood, beyond)),
            })
        }
    }
}
