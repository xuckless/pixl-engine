//! The packers of the tone and master nodes (wave 3, group 1): ToneMap,
//! Expand, PeakLimit, HeadroomCeiling, DisplayToneMap, GamutCompression and MasterLook
//! run as grade-family programs (`master.wgsl`, beside the guard whose
//! words and maths the final guard reuses) from the node's input into its
//! output (`GpuWork::graded`); InspectPlane's headroom plane is a graph-family
//! pointwise kernel. A measured peak or reach is a histogram counted on the
//! device (integer, exact), read back once, its percentile taken by the
//! CPU's own `master::nearest_rank`, and the apply planned from it.
//!
//! Every program's counts say what the CPU's detail says (what was held,
//! guarded, moved); they are read with whatever the render reads back.

use super::kernels::{
    Basis, Buf, GpuCx, GpuKernel, GpuWork, GradeStep, Layout, Shape, Step as WorkStep, cut,
    cut_layout,
};
use super::spec::{
    EXPAND, GAMUT_COMPRESS, HEADROOM_PLANE, MASTER_HOLD, MASTER_LOOK, PEAK_BINS, PEAK_LIMIT,
    PROFILE_TONE, Pack, ParityClass, REACH_BINS, TONE_MAP, ZERO_WORDS,
};
use super::{
    GuardSums, Kernel, Program, Read, SPARE_COUNTERS, Scratchpad, Tally, Then, ThenFn, guard_words,
    with_count,
};
use crate::color::grade::{GradeLayerReport, GradeReport, GradeStageReport};
use crate::color::master::{self, Ceiling, GamutTarget, MasterPeak, MasterReach, WHITE_NITS};
use crate::color::{ExpandOperator, ToneMapMode, ToneMapOperator, hdr, pixlrgb};
use crate::error::PixlError;
use crate::graph::nodes::pipeline::{
    display_tone_map::DisplayToneMap, expand::Expand, gamut_compression::GamutCompression,
    gamut_compression::GamutCompressionTarget, headroom_ceiling::HeadroomCeiling,
    inspect_plane::InspectKind, inspect_plane::InspectPlane, master_guard,
    master_guard::MasterGuard, master_look::MasterLook, master_look::MasterLookKind,
    peak_limit::PeakLimit, tone_map::ToneMap,
};
use crate::graph::{ColourState, PlaneRole, Referred};

/// The counter word a program's own kernel counts into.
const COUNTER: u32 = SPARE_COUNTERS as u32;

fn mat(m: &hdr::Mat3) -> [[f32; 3]; 3] {
    m.map(|r| r.map(|v| v as f32))
}

/// A one-op grade report: the line the device's read replaces.
fn report(line: String, guarded: bool) -> GradeReport {
    GradeReport {
        layers: vec![GradeLayerReport {
            name: String::new(),
            applied: true,
            opacity: 1.0,
            blend: String::new(),
            mask: None,
            masks: Vec::new(),
            stages: vec![GradeStageReport {
                space: "linear PixlRGB".to_string(),
                ops: vec![line],
            }],
            layer_ms: 0,
        }],
        clamped_samples: crate::color::grade::ClampedSamples::NotCounted,
        qualifier_coverage: Vec::new(),
        guarded_pixels: guarded.then_some(0),
        grade_ms: 0,
    }
}

/// The program's counts, once it has run: the guard's pulls (64-bit) and
/// the kernel's own count, made into the report's line.
fn counted(line: impl FnOnce(u64, u64) -> String + Send + 'static) -> Tally {
    Tally {
        at: 1,
        len: 3,
        op: (0, 0, 0),
        line: Box::new(move |w: &[u32]| {
            let word = |k: usize| u64::from(w.get(k).copied().unwrap_or(0));
            line(word(2), word(1) << 32 | word(0))
        }),
    }
}

/// A program on the node's RGB input, its output stating `colour`. Grey has
/// no kernel: the grade family works on RGB.
fn in_place(
    cx: &GpuCx,
    colour: ColourState,
    parity: ParityClass,
    program: impl FnOnce(u32, bool) -> Result<(Program, GradeReport), PixlError>,
) -> Result<GpuKernel, PixlError> {
    let Some((k, s)) = cx.input(0) else {
        return Err(PixlError::invariant(cx.field, "no image on port 0"));
    };
    let Layout::Image {
        channels, alpha, ..
    } = s.layout
    else {
        return Err(PixlError::invariant(cx.field, "no image on port 0"));
    };
    if channels != 3 {
        return Ok(GpuKernel::none(
            "the grade family's kernels take RGB; this image is grey",
        ));
    }
    let pixels = u32::try_from(s.rect.pixels()).map_err(|_| {
        PixlError::invalid(
            "inputs",
            "the image has more pixels than a GPU dispatch counts",
        )
    })?;
    let (program, report) = program(pixels, alpha)?;
    let output = match cut_layout(s, cx.out) {
        Layout::Image {
            channels, alpha, ..
        } => Layout::Image {
            channels,
            alpha,
            colour,
            basis: Basis::WORKING,
        },
        plane @ Layout::Plane { .. } => plane,
    };
    GpuWork::graded((k, s), cx.out, output, program, report, parity)
}

fn grade_step(kernel: Kernel, pixels: u32, fields: Pack) -> Result<super::Step, PixlError> {
    Ok(super::Step {
        kernel,
        words: with_count(pixels, fields)?,
    })
}

/// The steps and words of a program whose measure is read back before its
/// apply (`then`) is planned, and whose counts are read at its end.
fn measured(
    steps: Vec<super::Step>,
    bins: u64,
    then: ThenFn,
    what: &'static str,
    line: impl FnOnce(u64, u64) -> String + Send + 'static,
) -> Program {
    let at = steps.len();
    Program {
        steps,
        reads: vec![Read {
            before: at,
            from: Scratchpad::Words,
            at: 0,
            len: bins,
            what,
            op: Some((0, 0, 0)),
            then,
        }],
        tallies: vec![counted(line)],
        planes: 0,
        words: bins,
        counters: super::COUNTER_WORDS,
    }
}

/// A program of fixed steps, its counts read at its end.
fn stated(
    steps: Vec<super::Step>,
    line: impl FnOnce(u64, u64) -> String + Send + 'static,
) -> Program {
    Program {
        steps,
        reads: Vec::new(),
        tallies: vec![counted(line)],
        planes: 0,
        words: 0,
        counters: super::COUNTER_WORDS,
    }
}

/// The histogram's words cleared, as a step over its bins.
fn zero(bins: u64) -> Result<super::Step, PixlError> {
    let n = u32::try_from(bins)
        .map_err(|_| PixlError::invariant("gpu", "more bins than a dispatch counts"))?;
    grade_step(Kernel::ZeroWords, n, ZERO_WORDS.pack().u("at", 0))
}

fn bins_of(w: &[u32]) -> Vec<u64> {
    w.iter().map(|&c| u64::from(c)).collect()
}

/// The hold to a limit in `out`'s primaries (`master::hold`).
fn hold_step(
    pixels: u32,
    limit: &hdr::Limit,
    out: [[f64; 2]; 3],
) -> Result<super::Step, PixlError> {
    let t = limit.peak() / WHITE_NITS;
    let knee = match limit.named() {
        crate::color::HdrLimit::Rolloff { knee_nits, .. } => knee_nits / WHITE_NITS,
        crate::color::HdrLimit::Clip => t,
    };
    grade_step(
        Kernel::MasterHold,
        pixels,
        MASTER_HOLD
            .pack()
            .array("ictcp", &master::ictcp_words(out, t))
            .array("limit", &limit.words())
            .f("knee", knee)
            .u("counter", COUNTER),
    )
}

/// The final guard (`Guard::clip`) on the guard's own words.
fn guard_clip(pixels: u32) -> super::Step {
    super::Step {
        kernel: Kernel::GuardClip,
        words: guard_words(&pixlrgb::Guard::new(), pixels, GuardSums::DoubleSingle),
    }
}

/// The peak's histogram over the input, before anything moves it.
fn peak_steps(pixels: u32, alpha: bool) -> Result<(Vec<super::Step>, u64), PixlError> {
    let bins = master::bin_count() as u64;
    Ok((
        vec![
            zero(bins)?,
            grade_step(
                Kernel::PeakBins,
                pixels,
                PEAK_BINS
                    .pack()
                    .v3("luma", master::luma_weights())
                    .f("lowest", master::LOWEST_STOP as f32)
                    .f("per_stop", master::BINS_PER_STOP as f32)
                    .u("bins", bins as u32)
                    .u("at", 0)
                    .u("alpha_on", u32::from(alpha)),
            )?,
        ],
        bins,
    ))
}

/// A measured peak from its bins: the CPU's `peak_nits` on the device's counts.
fn peak_of(w: &[u32]) -> f32 {
    master::nearest_rank(&bins_of(w), master::PEAK_PERCENTILE)
        .map(master::upper_edge)
        .map_or(WHITE_NITS, |p| (p * WHITE_NITS).min(master::MAX_NITS))
}

pub(crate) fn tone_map(t: &ToneMap, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let colour = ColourState {
        headroom_nits: None,
        referred: Referred::Display,
        unbounded: false,
    };
    let t = t.clone();
    in_place(cx, colour, ParityClass::Pointwise, move |pixels, _| {
        let curve = hdr::Curve::new(t.operator, t.source_peak_nits, t.target_peak_nits);
        let fields = TONE_MAP
            .pack()
            .m3("to_2020", mat(&pixlrgb::to_rec2020()))
            .m3("from_2020", mat(&pixlrgb::from_rec2020()))
            .u(
                "operator",
                match t.operator {
                    ToneMapOperator::Clip => 0,
                    ToneMapOperator::Reinhard => 1,
                    ToneMapOperator::Hable => 2,
                    ToneMapOperator::Bt2390 => 3,
                },
            )
            .u(
                "mode",
                match t.mode {
                    ToneMapMode::PerChannel => 0,
                    ToneMapMode::MaxRgb => 1,
                    ToneMapMode::Luminance => 2,
                },
            )
            .f("target", curve.target)
            .f("w2", curve.w2)
            .f("norm", curve.norm)
            .f("src_max", curve.src_max)
            .f("tgt_max", curve.tgt_max)
            .v3(
                "luma",
                hdr::luma_weights(&crate::color::ColourSpaceRef::Rec2020)
                    .unwrap_or(hdr::REC2020_LUMA),
            );
        let line = format!(
            "tone map: {:?} {:?}, {} → {} cd/m²",
            t.operator, t.mode, t.source_peak_nits, t.target_peak_nits
        );
        Ok((
            Program::steps(vec![grade_step(Kernel::ToneMap, pixels, fields)?]),
            report(line, false),
        ))
    })
}

pub(crate) fn expand(e: &Expand, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let Some((_, s)) = cx.input(0) else {
        return Err(PixlError::invariant(cx.field, "no image on port 0"));
    };
    if let Layout::Image { colour, .. } = s.layout
        && colour.headroom_nits.is_some()
    {
        return Err(PixlError::invalid(
            "inputs",
            "the image already holds light above SDR white — Expand takes an SDR image",
        ));
    }
    let colour = ColourState {
        headroom_nits: Some(e.peak_nits),
        referred: Referred::Display,
        unbounded: true,
    };
    let e = e.clone();
    in_place(cx, colour, ParityClass::Pointwise, move |pixels, _| {
        let (operator, scale) = match e.operator {
            ExpandOperator::Linear { sdr_white_nits } => (0, sdr_white_nits / WHITE_NITS),
            ExpandOperator::Bt2446A => (1, 1.0),
        };
        let fields = EXPAND
            .pack()
            .m3("to_2020", mat(&pixlrgb::to_rec2020()))
            .m3("from_2020", mat(&pixlrgb::from_rec2020()))
            .u("operator", operator)
            .f("scale", scale);
        Ok((
            Program::steps(vec![grade_step(Kernel::Expand, pixels, fields)?]),
            report("expand".to_string(), false),
        ))
    })
}

pub(crate) fn peak_limit(l: &PeakLimit, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let Some((_, s)) = cx.input(0) else {
        return Err(PixlError::invariant(cx.field, "no image on port 0"));
    };
    let Layout::Image { colour: input, .. } = s.layout else {
        return Err(PixlError::invariant(cx.field, "no image on port 0"));
    };
    let colour = ColourState {
        headroom_nits: Some(l.peak_nits),
        ..input
    };
    let l = l.clone();
    in_place(cx, colour, ParityClass::Pointwise, move |pixels, _| {
        let limit = hdr::Limit::new(l.limit, l.peak_nits);
        let fields = PEAK_LIMIT
            .pack()
            .m3("to_2020", mat(&pixlrgb::to_rec2020()))
            .m3("from_2020", mat(&pixlrgb::from_rec2020()))
            .array("limit", &limit.words())
            .u("counter", COUNTER);
        Ok((
            stated(
                vec![grade_step(Kernel::PeakLimit, pixels, fields)?],
                |held, _| format!("{held} samples held to the peak"),
            ),
            report("peak_limit".to_string(), false),
        ))
    })
}

pub(crate) fn headroom_ceiling(h: &HeadroomCeiling, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let Some((_, s)) = cx.input(0) else {
        return Err(PixlError::invariant(cx.field, "no image on port 0"));
    };
    let Layout::Image { colour: input, .. } = s.layout else {
        return Err(PixlError::invariant(cx.field, "no image on port 0"));
    };
    let ceiling_of = |peak: f32| master::ceiling_nits(h.ceiling, peak);
    let ceiling = match (h.peak, h.ceiling) {
        (MasterPeak::Nits(n), _) => ceiling_of(n),
        (MasterPeak::Measured, Ceiling::Nits(_) | Ceiling::Display { .. }) => ceiling_of(0.0),
        (MasterPeak::Measured, Ceiling::Peak) => {
            return Ok(GpuKernel::none(
                "a measured peak under Ceiling::Peak sets the output's headroom only once it is measured; state the peak, or the ceiling",
            ));
        }
    };
    let colour = ColourState {
        headroom_nits: Some(ceiling),
        ..input
    };
    let (peak, stated_ceiling) = (h.peak, h.ceiling);
    let rec2020 = GamutTarget::pq(ceiling).primaries;
    in_place(
        cx,
        colour,
        ParityClass::Transcendental,
        move |pixels, alpha| {
            let counts = |held: u64, guarded: u64| format!("{held} held, {guarded} guarded");
            let program = match peak {
                MasterPeak::Nits(n) => {
                    let limit = master::ceiling_limit(n, ceiling);
                    stated(
                        vec![guard_clip(pixels), hold_step(pixels, &limit, rec2020)?],
                        move |held, guarded| {
                            format!(
                                "peak {n} cd/m², ceiling {ceiling}; {}",
                                counts(held, guarded)
                            )
                        },
                    )
                }
                MasterPeak::Measured => {
                    let (mut steps, bins) = peak_steps(pixels, alpha)?;
                    steps.push(guard_clip(pixels));
                    let then: ThenFn = Box::new(move |w: &[u32]| {
                        let peak = peak_of(w);
                        let ceiling = master::ceiling_nits(stated_ceiling, peak);
                        let limit = master::ceiling_limit(peak, ceiling);
                        Ok(Then {
                            steps: vec![hold_step(pixels, &limit, rec2020)?],
                            line: Some(format!("peak {peak} cd/m² (measured), ceiling {ceiling}")),
                        })
                    });
                    measured(steps, bins, then, "the peak's histogram", counts)
                }
            };
            Ok((program, report("headroom ceiling".to_string(), true)))
        },
    )
}

pub(crate) fn display_tone_map(d: &DisplayToneMap, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let colour = ColourState {
        headroom_nits: None,
        referred: Referred::Display,
        unbounded: false,
    };
    let peak = d.peak;
    let to_white = GamutTarget::display_p3(1.0).primaries;
    in_place(
        cx,
        colour,
        ParityClass::Transcendental,
        move |pixels, alpha| {
            let hold = move |peak: f32| -> Result<Vec<super::Step>, PixlError> {
                master::display_tone_map(peak)
                    .map(|limit| hold_step(pixels, &limit, to_white))
                    .into_iter()
                    .collect()
            };
            let counts =
                |rolled: u64, guarded: u64| format!("{rolled} rolled off, {guarded} guarded");
            let program = match peak {
                MasterPeak::Nits(n) => {
                    let mut steps = vec![guard_clip(pixels)];
                    steps.extend(hold(n)?);
                    stated(steps, move |r, g| {
                        format!("from {n} cd/m²: {}", counts(r, g))
                    })
                }
                MasterPeak::Measured => {
                    let (mut steps, bins) = peak_steps(pixels, alpha)?;
                    steps.push(guard_clip(pixels));
                    let then: ThenFn = Box::new(move |w: &[u32]| {
                        let peak = peak_of(w);
                        Ok(Then {
                            steps: hold(peak)?,
                            line: Some(format!("from {peak} cd/m² (measured)")),
                        })
                    });
                    measured(steps, bins, then, "the peak's histogram", counts)
                }
            };
            Ok((program, report("display tone map".to_string(), true)))
        },
    )
}

/// The compression's step toward `target` at a reach, or none when the
/// picture fits.
fn compress_steps(
    pixels: u32,
    target: GamutTarget,
    reach: f64,
) -> Result<Vec<super::Step>, PixlError> {
    master::Compression::new(reach, master::GAMUT_ZONE_WIDTH)
        .map(|comp| {
            grade_step(
                Kernel::GamutCompress,
                pixels,
                GAMUT_COMPRESS
                    .pack()
                    .array("ictcp", &master::ictcp_words(target.primaries, target.top))
                    .f("knee", comp.knee as f32)
                    .f("scale", comp.scale as f32)
                    .f("power", master::GAMUT_POWER as f32)
                    .u("counter", COUNTER),
            )
        })
        .into_iter()
        .collect()
}

pub(crate) fn gamut_compression(g: &GamutCompression, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let Some((_, s)) = cx.input(0) else {
        return Err(PixlError::invariant(cx.field, "no image on port 0"));
    };
    let Layout::Image { colour, .. } = s.layout else {
        return Err(PixlError::invariant(cx.field, "no image on port 0"));
    };
    let top = colour.headroom_nits.map_or(1.0, |n| n / WHITE_NITS);
    // A stated target's input is not the master's guarded picture: the
    // final guard runs first, as on the CPU.
    let (target, guard) = match g.target {
        GamutCompressionTarget::DisplayP3 => (GamutTarget::display_p3(top), false),
        GamutCompressionTarget::Rec2020 => (GamutTarget::pq(top * WHITE_NITS), false),
        GamutCompressionTarget::Stated { primaries } => (GamutTarget { primaries, top }, true),
    };
    let reach = g.reach;
    in_place(
        cx,
        colour,
        ParityClass::Transcendental,
        move |pixels, alpha| {
            let guarded = || guard.then(|| guard_clip(pixels)).into_iter();
            let program = match reach {
                MasterReach::Stated(r) => stated(
                    guarded()
                        .chain(compress_steps(pixels, target, f64::from(r))?)
                        .collect(),
                    move |moved, g| match guard {
                        false => format!("reach {r}, {moved} pixels moved"),
                        true => format!("reach {r}, {moved} pixels moved, {g} guarded"),
                    },
                ),
                MasterReach::Measured => {
                    let bins = master::reach_bins() as u64;
                    let steps = guarded()
                        .chain([
                            zero(bins)?,
                            grade_step(
                                Kernel::ReachBins,
                                pixels,
                                REACH_BINS
                                    .pack()
                                    .array(
                                        "ictcp",
                                        &master::ictcp_words(target.primaries, target.top),
                                    )
                                    .f("per_stop", master::BINS_PER_STOP as f32)
                                    .u("bins", bins as u32)
                                    .u("at", 0)
                                    .u("alpha_on", u32::from(alpha)),
                            )?,
                        ])
                        .collect();
                    let then: ThenFn = Box::new(move |w: &[u32]| {
                        // Rounded through `f32`, as the CPU node states it.
                        let reach = master::nearest_rank(&bins_of(w), master::REACH_PERCENTILE)
                            .map_or(1.0, master::reach_of_bin)
                            as f32;
                        Ok(Then {
                            steps: compress_steps(pixels, target, f64::from(reach))?,
                            line: Some(format!("reach {reach} (measured)")),
                        })
                    });
                    measured(
                        steps,
                        bins,
                        then,
                        "the reach's histogram",
                        move |moved, g| match guard {
                            false => format!("{moved} pixels moved"),
                            true => format!("{moved} pixels moved, {g} guarded"),
                        },
                    )
                }
            };
            Ok((program, report("gamut compression".to_string(), false)))
        },
    )
}

/// The guard over one step (`graph::nodes::pipeline::master_guard`): the
/// colours marked on `before`, then `image` pulled back where it left them.
pub(crate) fn master_guard(_node: &MasterGuard, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (kb, before, ..) = cx.image(master_guard::BEFORE)?;
    let (ki, image, channels, _, colour) = cx.image(master_guard::IMAGE)?;
    if channels != 3 {
        return Ok(GpuKernel::none(
            "the guard's kernels take RGB; this image is grey",
        ));
    }
    let pixels = u32::try_from(cx.out.pixels()).map_err(|_| {
        PixlError::invalid(
            "inputs",
            "the image has more pixels than a GPU dispatch counts",
        )
    })?;
    let words = guard_words(&pixlrgb::Guard::new(), pixels, GuardSums::DoubleSingle);
    let program = |kernel, tallies| Program {
        steps: vec![super::Step {
            kernel,
            words: words.clone(),
        }],
        reads: Vec::new(),
        tallies,
        planes: 0,
        words: 0,
        counters: super::COUNTER_WORDS,
    };
    let output = match cut_layout(image, cx.out) {
        Layout::Image {
            channels, alpha, ..
        } => Layout::Image {
            channels,
            alpha,
            colour,
            basis: Basis::WORKING,
        },
        plane @ Layout::Plane { .. } => plane,
    };
    let mut work = GpuWork::of(output);
    // Each input on the node's rectangle: itself, or cut to it.
    let mut on_rect = |k: usize, s: Shape| -> Result<Buf, PixlError> {
        if s.rect == cx.out {
            return Ok(Buf::Input(k));
        }
        let cut_to = Buf::Work(work.buffers.len());
        work.buffers.push(Shape {
            rect: cx.out,
            layout: cut_layout(s, cx.out),
        });
        work.steps
            .push(WorkStep::Kernel(cut(Buf::Input(k), cut_to.clone())?));
        Ok(cut_to)
    };
    let before = on_rect(kb, before)?;
    let image_on = on_rect(ki, image)?;
    // The mark writes no picture: it runs on a buffer of its own.
    let marked = Buf::Work(work.buffers.len());
    work.buffers.push(Shape {
        rect: cx.out,
        layout: output,
    });
    let unreported = GradeReport {
        layers: Vec::new(),
        ..report(String::new(), true)
    };
    for (from, on, program, report) in [
        (
            before,
            marked,
            program(Kernel::GuardMark, Vec::new()),
            unreported,
        ),
        (
            image_on,
            Buf::Output,
            program(
                Kernel::GuardStep,
                vec![counted(|_, pulled| format!("{pulled} pulled back"))],
            ),
            report(String::new(), true),
        ),
    ] {
        work.steps.push(WorkStep::Grade(GradeStep {
            from,
            on,
            parity: ParityClass::Pointwise,
            program,
            report,
        }));
    }
    Ok(GpuKernel::Work(work))
}

pub(crate) fn master_look(m: &MasterLook, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let Some((_, s)) = cx.input(0) else {
        return Err(PixlError::invariant(cx.field, "no image on port 0"));
    };
    let Layout::Image { colour, .. } = s.layout else {
        return Err(PixlError::invariant(cx.field, "no image on port 0"));
    };
    let (to_prophoto, from_prophoto) = crate::raw::look::working_to_prophoto();
    let look = m.look.clone();
    in_place(cx, colour, ParityClass::Pointwise, move |pixels, _| {
        let guard = guard_words(&pixlrgb::Guard::new(), pixels, GuardSums::DoubleSingle);
        let apply = match &look {
            MasterLookKind::Pixl { version } => {
                let l = crate::raw::look::Look::version(*version)?;
                let t = &l.table;
                let count = |n: usize| {
                    u32::try_from(n)
                        .map_err(|_| PixlError::invalid("look", "a table past a GPU word"))
                };
                let entries: Vec<f32> = t.entries.iter().flatten().copied().collect();
                grade_step(
                    Kernel::MasterLook,
                    pixels,
                    MASTER_LOOK
                        .pack()
                        .m3("to_prophoto", mat(&to_prophoto))
                        .m3("from_prophoto", mat(&from_prophoto))
                        .u("hue", count(t.hue_divisions)?)
                        .u("sat", count(t.sat_divisions)?)
                        .u("val", count(t.val_divisions)?)
                        .u("tone_on", u32::from(colour.referred == Referred::Scene))
                        .u(
                            "shape",
                            match l.tone.shape {
                                crate::raw::look::ToneShape::Lift => 0,
                                crate::raw::look::ToneShape::TwoSided => 1,
                            },
                        )
                        .f("contrast", l.tone.contrast as f32)
                        .f("pivot", l.tone.pivot as f32)
                        .f("width", l.tone.width_stops as f32)
                        .v3("luma", pixlrgb::luma())
                        .u("counter", COUNTER)
                        .array("entries", &entries),
                )?
            }
            MasterLookKind::ProfileTone { points } => {
                let flat: Vec<f32> = points.iter().flatten().copied().collect();
                grade_step(
                    Kernel::ProfileTone,
                    pixels,
                    PROFILE_TONE
                        .pack()
                        .m3("to_prophoto", mat(&to_prophoto))
                        .m3("from_prophoto", mat(&from_prophoto))
                        .u("counter", COUNTER)
                        .u("count", points.len() as u32)
                        .array("points", &flat),
                )?
            }
        };
        let steps = vec![
            super::Step {
                kernel: Kernel::GuardMark,
                words: guard.clone(),
            },
            apply,
            super::Step {
                kernel: Kernel::GuardStep,
                words: guard,
            },
        ];
        Ok((
            stated(steps, |changed, pulled| {
                format!("{changed} pixels changed, {pulled} pulled back")
            }),
            report("master look".to_string(), true),
        ))
    })
}

pub(crate) fn inspect_plane(i: &InspectPlane, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let stops = match &i.inspect {
        InspectKind::Headroom { stops } => *stops,
        InspectKind::GamutWarning { .. } => {
            return Ok(GpuKernel::none(
                "a gamut warning proofs through Little CMS, a library on the CPU",
            ));
        }
    };
    let Some((k, _)) = cx.input(0) else {
        return Err(PixlError::invariant(cx.field, "no image on port 0"));
    };
    let fields = HEADROOM_PLANE
        .pack()
        .m3("to_2020", mat(&pixlrgb::to_rec2020()))
        .f("white", WHITE_NITS)
        .f("stops", stops)
        .v3(
            "luma",
            hdr::luma_weights(&crate::color::ColourSpaceRef::Rec2020).unwrap_or(hdr::REC2020_LUMA),
        );
    Ok(GpuWork::one(
        Layout::Plane {
            role: PlaneRole::Weight,
        },
        super::kernels::step(
            &HEADROOM_PLANE,
            Buf::Output,
            [Some(Buf::Input(k)), None, None],
            fields,
        )?,
    ))
}
