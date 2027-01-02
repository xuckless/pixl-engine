//! The grade executor: resolve a [`Grade`] into a plan with every LUT already
//! read and every matrix already built, then run it over `f32` samples in the
//! linear working space.
//!
//! Every operation's maths is stated on its request type in [`super::grade`];
//! this module is the code for those statements and nothing more. Alpha never
//! comes here — the colour stage splits it off — and nothing here allocates a
//! second copy of the image except the qualifier's mask plane and the
//! denoiser's four working planes ([`super::denoise`]).

use std::borrow::Cow;
use std::sync::Arc;
use std::time::Instant;

use sha2::{Digest, Sha256};

use crate::cancel::Cancel;
use crate::color::cms::AnalyticParts;
use crate::color::grade::{
    BandAdjust, Blend, BlendMode, Bloom, Cdl, ChannelMixer, ColourGrade, Curve, CurveReach, Curves,
    Defringe, Dehaze, Denoise, Density, GainBalance, GaussianBlur, Grade, GradeLayerReport,
    GradeOp, GradeReport, GradeSpace, GradeStage, GradeStageReport, GradientMap, Grain, Halation,
    HighPass, HslBands, HslKey, KeyBand, Levels, LocalContrast, LogWheels, LumaPrimary, LutRef,
    MotionBlur, ParametricCurve, Posterize, Primary, Rgb, SelectiveColour, Sharpen, Threshold,
    Tone, ToneBase, Vibrance, Vignette, VignetteStyle, WhiteBalance,
};
use crate::color::lut::{self, Lut, LutKind, OutOfDomain};
use crate::color::mask::{FeatherEdge, MaskBounds, MaskReport};
use crate::color::mask_raster;
use crate::color::mask_run::{self, MaskPlan};
use crate::color::{
    ColourSpaceRef, RenderingIntent, cms, denoise, detail, effects, hdr, laplacian, pixlrgb,
};
use crate::error::PixlError;
use crate::framing::Window;
use crate::graph::value::copy_on;
use crate::graph::{NodeKey, RenderCache, RenderSpan, Resources};
use crate::limits::Cap;
use crate::par;
use crate::request::MaskProbe;
use crate::request::PlaneNoise;
use crate::sanity::Pieces;
use crate::time::Rational;

/// BT.709 luminance weights: the fallback for a caller-supplied ICC profile,
/// whose primaries PIXL does not read, and the CDL's weights by specification.
pub(crate) const BT709: [f32; 3] = [0.2126, 0.7152, 0.0722];

// ── Plan ─────────────────────────────────────────────────────────────────────

/// A grade with every file read and every number derived, ready to run. Built
/// by [`plan`] before any pixel moves, so no I/O happens mid-pixel.
pub struct GradePlan {
    pub layers: Vec<LayerPlan>,
    /// The master's guard ([`pixlrgb::Guard`]), run after every stage and
    /// every layer's composite when set. The graph states it as
    /// `MasterGuard` nodes under `ColourPolicy::Master`, so only tests set it.
    pub(crate) guard: Option<pixlrgb::Guard>,
}

impl GradePlan {
    /// This plan with the master's guard, for `channels` colour channels
    /// (grey has no chromaticity to guard).
    #[cfg(test)]
    pub(crate) fn guarded(mut self, grey: bool) -> Self {
        self.guard = (!grey).then(pixlrgb::Guard::new);
        self
    }
}

/// One layer, resolved.
pub struct LayerPlan {
    pub name: String,
    pub enabled: bool,
    pub opacity: f32,
    pub mask: Option<MaskPlan>,
    pub blend: BlendPlan,
    pub stages: Vec<StagePlan>,
}

impl LayerPlan {
    /// Whether the layer changes anything: on, at an opacity above 0.
    pub(crate) fn runs(&self) -> bool {
        self.enabled && self.opacity != 0.0
    }

    /// Whether the composite needs the layer's input kept. `Normal` at full
    /// opacity with no mask replaces the pixels outright, so the stages can
    /// run in place and nothing has to be copied.
    pub(crate) fn needs_input(&self) -> bool {
        self.mask.is_some() || self.opacity < 1.0 || self.blend.mode != BlendMode::Normal
    }

    /// How far this layer's stages read past a pixel: every op's reach,
    /// added along the run (stages and ops run one after another, each
    /// reading the last one's output; item 82). `usize::MAX` when an op
    /// measures what it is shown.
    ///
    /// `field` is the layer's path (`grade.layers[0]`); a group's mask
    /// whose refined planes `held` holds reaches only past them (E62).
    fn stages_reach(&self, field: &str, held: Option<&crate::held::HeldMeasurements>) -> usize {
        in_sequence(self.stages.iter().enumerate().map(|(si, s)| {
            in_sequence(
                s.ops
                    .iter()
                    .enumerate()
                    .map(|(oi, op)| op.reach(&format!("{field}.stages[{si}].ops[{oi}]"), held)),
            )
        }))
    }

    /// The rectangle of a `width × height` buffer this masked layer runs
    /// over (E37): its mask's exact support (`support`, where the plane is
    /// non-zero at all) grown by [`LayerPlan::stages_reach`], by
    /// [`MaskPlan::work_rect`]. `None` runs the layer over the whole buffer:
    /// no mask, an op that measures, or a rectangle not worth cropping to.
    /// Either way the bytes are the same; `MaskReport::ran_over` says which.
    fn work_rect(
        &self,
        support: Option<MaskBounds>,
        (width, height): (u32, u32),
        field: &str,
        held: Option<&crate::held::HeldMeasurements>,
    ) -> Option<MaskBounds> {
        let mask = self.mask.as_ref()?;
        match self.stages_reach(field, held) {
            usize::MAX => None,
            reach => mask.work_rect(support, reach, width, height),
        }
    }
}

/// A blend, with the way into its space already built. `Normal` needs no
/// space at all: the formula ignores the input, so there is nothing to
/// transform.
pub struct BlendPlan {
    pub mode: BlendMode,
    /// `None` for `Normal`, for the working space itself, and for an HDR
    /// space (which is entered by its transfer function instead).
    moves: Option<SpaceMoves>,
    hdr: Option<(u8, HdrScale)>,
    /// A display-range mode in an SDR encoded space of an HDR pipeline with
    /// headroom: each channel's linear value, in the space's primaries, on
    /// the effects' [`ToneScale`] (Pass 77).
    domain: Option<BlendDomain>,
    /// A display-range mode in an SDR encoded space (or on the tone scale):
    /// a stray input outside `0..=1` is clamped into it, and counted (see
    /// [`BlendMode`]).
    clamp_inputs: bool,
    pub(crate) description: String,
}

/// `[enter, leave]` of the space a stage, a blend or a key stands in, as the
/// device's moves; `None` through Little CMS, which has no kernel.
pub(crate) fn device_moves(
    moves: Option<&SpaceMoves>,
    hdr: Option<(u8, HdrScale)>,
) -> Option<[AnalyticParts; 2]> {
    match (moves, hdr) {
        (Some(m), _) => Some([m.enter.analytic_parts()?, m.leave.analytic_parts()?]),
        (None, Some((transfer, s))) => AnalyticParts::signal(transfer, s.white_nits, s.peak_nits),
        (None, None) => Some([AnalyticParts::SAME; 2]),
    }
}

impl StagePlan {
    /// Whether the stage's values are not the working space's.
    fn space_moves(&self) -> bool {
        self.moves.is_some() || self.hdr.is_some()
    }

    /// The stage's space as [`device_moves`] states it.
    pub(crate) fn device_moves(&self) -> Option<[AnalyticParts; 2]> {
        device_moves(self.moves.as_ref(), self.hdr)
    }
}

impl BlendPlan {
    /// The blend's space as [`device_moves`] states it, the tone scale's
    /// domain included.
    pub(crate) fn device_moves(&self) -> Option<[AnalyticParts; 2]> {
        match self.domain {
            Some(d) => {
                let wide = |m: Option<[[f32; 3]; 3]>| m.map(|m| m.map(|r| r.map(f64::from)));
                Some(AnalyticParts::tones(
                    d.tones.words(),
                    wide(d.into),
                    wide(d.out_of),
                ))
            }
            None => device_moves(self.moves.as_ref(), self.hdr),
        }
    }

    pub(crate) fn clamps_inputs(&self) -> bool {
        self.clamp_inputs
    }
}

/// The tone scale a display-range blend reads in an HDR pipeline: the
/// working space into the blend space's linear primaries (`None` when they
/// are the same, or the picture is grey), then each channel on the scale.
#[derive(Debug, Clone, Copy)]
struct BlendDomain {
    into: Option<[[f32; 3]; 3]>,
    out_of: Option<[[f32; 3]; 3]>,
    tones: ToneScale,
}

/// The way into an encoded SDR space from the working space and back, built
/// once at plan time: analytic for a space PIXL defines, a Little CMS
/// transform for a caller's profile (see [`cms::SpaceMove`]).
pub struct SpaceMoves {
    pub enter: cms::SpaceMove,
    pub leave: cms::SpaceMove,
}

impl SpaceMoves {
    pub(crate) fn new(
        space: &ColourSpaceRef,
        grey: bool,
        intent: RenderingIntent,
        black_point_compensation: bool,
    ) -> Result<SpaceMoves, PixlError> {
        let channels = if grey { 1 } else { 3 };
        // A caller's profile is built once for both ways.
        if matches!(space, ColourSpaceRef::Icc(_)) {
            let profile = cms::profile_for(space)?;
            let (known, bpc) = (Some(space), black_point_compensation);
            return Ok(SpaceMoves {
                enter: cms::SpaceMove::into_space(known, &profile, channels, intent, bpc)?,
                leave: cms::SpaceMove::out_of_space(known, &profile, channels, intent, bpc)?,
            });
        }
        Ok(SpaceMoves {
            enter: cms::SpaceMove::into_named(space, channels, intent, black_point_compensation)?,
            leave: cms::SpaceMove::out_of_named(space, channels, intent, black_point_compensation)?,
        })
    }
}

/// What the working space's numbers mean in cd/m² while an HDR pipeline runs:
/// the way into and out of a `Rec2100Pq` / `Rec2100Hlg` grade stage.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HdrScale {
    /// The luminance `1.0` in the working space stands for.
    pub white_nits: f32,
    /// HLG's nominal display peak for the OOTF, which is also where an HLG
    /// stage's values clip (the OOTF's scene value is clamped at 1). A PQ
    /// stage does not clip here: its signal holds everything up to PQ's own
    /// 10 000 cd/m², and only the egress limits to the peak.
    pub peak_nits: f32,
    /// The top of the scale the effects read a tone on ([`ToneScale`]): the
    /// stated peak in an explicit HDR pipeline,
    /// [`crate::color::master::EFFECTS_PEAK_NITS`] in the master.
    pub effects_peak_nits: f32,
}

impl HdrScale {
    /// Whether the working space holds values above 1.0 by design — an HDR
    /// pipeline whose peak sits above its white (Preserve or Assign with
    /// `hdr`, an expansion). A tone map's white *is* its peak, SDR or HDR.
    pub fn has_headroom(&self) -> bool {
        self.peak_nits > self.white_nits
    }

    /// The scale the effects read a tone on, in a pipeline with headroom.
    pub(crate) fn tones(&self) -> Option<ToneScale> {
        self.has_headroom()
            .then(|| ToneScale::new(self.white_nits, self.effects_peak_nits))
    }
}

/// How an effect reads a pixel's tone in an HDR pipeline with headroom
/// (Pass 77): the pixel's linear luminance `Y` (`1.0` =
/// white, in the working space whatever the stage's space), on PQ's scale
/// and divided by PQ of the pipeline's effects peak,
///
/// ```text
/// l = clamp(PQ⁻¹(Y × white) / PQ⁻¹(peak), 0, 1)
/// ```
///
/// White sits at 0.77 of the master's scale (1000 cd/m²), 18% grey at 0.55,
/// 1% of white at 0.25. Grain and clarity's midtone weight `4l(1 − l)`, the
/// colour wheels' ranges and the vignette's highlight protection read `l`
/// for what an SDR pipeline reads as the stage's luminance clamped to
/// `0..=1`; Screen, Overlay, HardLight and SoftLight read each channel's
/// linear value on the same scale. It is a function of the pixel alone, so
/// a region is the full render cut.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ToneScale {
    white_nits: f32,
    peak_nits: f32,
    /// PQ⁻¹ of the peak.
    top: f32,
}

impl ToneScale {
    pub(crate) fn new(white_nits: f32, peak_nits: f32) -> ToneScale {
        ToneScale {
            white_nits,
            peak_nits,
            top: hdr::pq_inverse_eotf(peak_nits),
        }
    }

    /// A linear value (`1.0` = white) on the scale, unclamped (a negative
    /// keeps its sign).
    #[inline]
    pub(crate) fn of(&self, v: f32) -> f32 {
        v.signum() * hdr::pq_inverse_eotf(v.abs() * self.white_nits) / self.top
    }

    /// A tone on the scale back to a linear value.
    #[inline]
    pub(crate) fn back(&self, l: f32) -> f32 {
        l.signum() * hdr::pq_eotf(l.abs() * self.top) / self.white_nits
    }

    /// A luminance's tone, clamped to `0..=1`.
    #[inline]
    pub(crate) fn tone(&self, y: f32) -> f32 {
        self.of(y.max(0.0)).clamp(0.0, 1.0)
    }

    /// The scale as the GPU's effects read it: white in nits and PQ⁻¹ of
    /// the peak (`gpu::effects`).
    pub(crate) fn words(&self) -> [f32; 2] {
        [self.white_nits, self.top]
    }

    fn describe(&self) -> String {
        format!("tones on PQ's scale to {} cd/m²", self.peak_nits)
    }
}

pub struct StagePlan {
    pub space: GradeSpace,
    /// `None` for the working space itself and for an HDR stage.
    pub moves: Option<SpaceMoves>,
    /// Set for a `Rec2100Pq` / `Rec2100Hlg` stage: the transfer code and the
    /// nits scale that take the working space into that encoding and back.
    pub hdr: Option<(u8, HdrScale)>,
    /// Luminance weights of the stage's space (the sample itself for grey).
    pub luma: [f32; 3],
    /// Set when `luma` is the BT.709 fallback rather than the space's own.
    pub luma_assumed: bool,
    /// The scale the effects read a tone on: set in an HDR pipeline with
    /// headroom, `None` in an SDR one (the stage's luminance, clamped).
    pub tones: Option<ToneScale>,
    pub ops: Vec<PlannedOp>,
}

/// Tone's base planned for the frame (Passes 106b, 118a).
#[derive(Debug, Clone, Copy)]
pub enum PlannedBase {
    /// The guided filter's radius in frame pixels and its ε.
    Guided { radius_px: usize, epsilon: f32 },
    /// The local Laplacian's depth, edge threshold and level spacing.
    LocalLaplacian {
        depth: u32,
        sigma: f32,
        spacing: f32,
    },
}

impl PlannedBase {
    /// Against the frame, as smoothing's radius is.
    pub(crate) fn of(b: &ToneBase, width: u32, height: u32) -> PlannedBase {
        let shorter = width.min(height);
        match b {
            ToneBase::Guided(g) => PlannedBase::Guided {
                radius_px: g.radius_px(shorter),
                epsilon: g.epsilon,
            },
            ToneBase::LocalLaplacian(l) => PlannedBase::LocalLaplacian {
                depth: l.depth(shorter),
                sigma: l.sigma,
                spacing: l.spacing,
            },
        }
    }

    pub(crate) fn reach(&self) -> usize {
        match *self {
            PlannedBase::Guided { radius_px, .. } => detail::fast_guided_reach(radius_px),
            PlannedBase::LocalLaplacian { depth, .. } => laplacian::reach(depth),
        }
    }
}

pub enum PlannedOp {
    Lut {
        lut: Arc<Lut>,
        amount: f32,
        out_of_domain: OutOfDomain,
        name: String,
    },
    Primary(Primary),
    Qualifier {
        key: HslKey,
        correction: Primary,
    },
    /// With a base (Passes 106b, 118a), planned for the frame.
    Tone(Tone, Option<PlannedBase>),
    WhiteBalance {
        wb: WhiteBalance,
        /// The adaptation, already in the stage's RGB.
        matrix: [[f32; 3]; 3],
    },
    Vibrance(Vibrance),
    /// E78: the op as stated.
    LumaPrimary(LumaPrimary),
    /// E75: the op, and its gains in the stage's RGB.
    GainBalance {
        op: GainBalance,
        gains: [f32; 3],
    },
    /// Boxed: nine splines of three vectors each would dwarf every other
    /// variant.
    Curves(Box<PlannedCurves>),
    ParametricCurve(Box<PlannedParametric>),
    HslBands(HslBands),
    PerceptualHsl(Box<crate::color::perceptual::Planned>, HslBands),
    Cdl(Cdl),
    Denoise(Denoise),
    Sharpen(Sharpen),
    /// The op, and its reach in the frame's pixels.
    LocalContrast(LocalContrast, usize),
    Dehaze(Dehaze),
    Vignette(Vignette),
    Grain(Grain),
    /// E41: the op, its colour in the stage's space and its reach in the
    /// frame's pixels.
    Halation {
        op: Halation,
        colour: [f32; 3],
        reach: usize,
    },
    /// E42: as [`PlannedOp::Halation`].
    Bloom {
        op: Bloom,
        colour: [f32; 3],
        reach: usize,
    },
    /// E44: the op planned in ICtCp, and as stated.
    Density(Box<crate::color::perceptual::PlannedDensity>, Density),
    /// Photoshop's Levels etc.: as stated. The blur trio reads neighbours;
    /// their reaches are [`PlannedOp::reach`]'s.
    Levels(Levels),
    Threshold(Threshold),
    Posterize(Posterize),
    GradientMap(GradientMap),
    SelectiveColour(SelectiveColour),
    GaussianBlur(GaussianBlur),
    MotionBlur(MotionBlur),
    HighPass(HighPass),
    ColourGrade(ColourGrade),
    LogWheels(LogWheels),
    /// The rows, output channel by output channel.
    ChannelMixer([[f32; 3]; 3]),
    /// The op, and its edge key's `σ` in the frame's pixels.
    Defringe(Defringe, f32),
    /// The colour in the stage's space (only the first entry on one
    /// channel), the amount, and how it was stated.
    AddColour {
        colour: [f32; 3],
        amount: f32,
        stated: String,
    },
    /// The colour in the stage's space, and how it was stated.
    Fill {
        colour: [f32; 3],
        stated: String,
    },
    Masked {
        mask: Box<MaskPlan>,
        opacity: f32,
        ops: Vec<PlannedOp>,
    },
    /// An op whose adjustment is smoothed (Pass 94a,
    /// [`crate::color::smoothing`]): it runs as itself, then its change is
    /// smoothed where the picture is flat.
    Smoothed {
        op: Box<PlannedOp>,
        plan: crate::color::smoothing::Plan,
    },
}

impl PlannedOp {
    /// How far this operation reads from the pixel it writes, or `0` when it
    /// reads only that pixel; `usize::MAX` when what it writes depends on
    /// everything it is shown.
    ///
    /// A masked group pads its crop by this. That is sound because every
    /// spatial operation here sums exactly — the Gaussians tap by tap in a
    /// fixed order, the box means and the feather in fixed point — so a
    /// pixel whose window lies inside the crop gets the frame's value. A
    /// denoiser and Dehaze *measure* what they are shown (the noise, the
    /// atmospheric light), which no padding makes local.
    ///
    /// Operations that run one after another read through each other, so
    /// their reaches add (Pass 129: a group's inner operations used to take
    /// the widest, which a second spatial operation read past).
    ///
    /// `field` is the op's path; a group's mask whose refined planes `held`
    /// holds reaches only past them (E62), as in [`PlannedOp::window`]. (A
    /// group holds no group, `grade.rs`'s depth-1 rule, so a group's crop
    /// never meets a mask here; the arm states the same reach regardless.)
    fn reach(&self, field: &str, held: Option<&crate::held::HeldMeasurements>) -> usize {
        match self {
            PlannedOp::Qualifier { key, .. } => key.blur_radius as usize * 3,
            PlannedOp::Denoise(_) | PlannedOp::Dehaze(_) => usize::MAX,
            PlannedOp::LocalContrast(_, reach) => *reach,
            PlannedOp::Sharpen(s) => detail::sharpen_reach(s),
            PlannedOp::Defringe(_, sigma_px) => detail::edge_reach(*sigma_px),
            PlannedOp::Tone(_, Some(b)) => b.reach(),
            PlannedOp::Halation { reach, .. } | PlannedOp::Bloom { reach, .. } => *reach,
            PlannedOp::GaussianBlur(g) => detail::gaussian_reach(g.sigma),
            PlannedOp::HighPass(h) => detail::gaussian_reach(h.sigma),
            PlannedOp::MotionBlur(m) => detail::motion_reach(m.distance),
            // Pointwise, but placed in the frame: a cropped run is told where
            // it sits, so the same pixel gets the same value.
            PlannedOp::Vignette(_)
            | PlannedOp::Grain(_)
            | PlannedOp::ColourGrade(_)
            | PlannedOp::LogWheels(_)
            | PlannedOp::ChannelMixer(_) => 0,
            PlannedOp::Masked { mask, ops, .. } => group_reach(ops, field, held)
                .saturating_add(mask.feather_support_held(&format!("{field}.mask"), held)),
            // The op's own window around a pixel, then the field's filter
            // around that: the two add.
            PlannedOp::Smoothed { op, plan } => op
                .reach(field, held)
                .saturating_add(crate::color::smoothing::reach(plan)),
            _ => 0,
        }
    }
}

/// How far the operations of the masked group at `field` read past a pixel,
/// run one after another: what its rectangle is grown by, on the processor
/// and the device.
pub(crate) fn group_reach(
    ops: &[PlannedOp],
    field: &str,
    held: Option<&crate::held::HeldMeasurements>,
) -> usize {
    in_sequence(
        ops.iter()
            .enumerate()
            .map(|(oi, op)| op.reach(&format!("{field}.ops[{oi}]"), held)),
    )
}

/// How many `Qualifier`s a run of operations holds, a group's own counted
/// in place: the count [`Inspect::QualifierKey`] numbers.
pub(crate) fn qualifiers_in(ops: &[PlannedOp]) -> u32 {
    ops.iter()
        .map(|op| match op {
            PlannedOp::Qualifier { .. } => 1,
            PlannedOp::Masked { ops, .. } => qualifiers_in(ops),
            PlannedOp::Smoothed { op, .. } => qualifiers_in(std::slice::from_ref(op)),
            _ => 0,
        })
        .sum()
}

/// Reaches of operations run one after another: each reads the last one's
/// output, so they add (`usize::MAX`, an operation that measures, stays).
fn in_sequence(reaches: impl Iterator<Item = usize>) -> usize {
    reaches.fold(0, usize::saturating_add)
}

/// One op of a grade that measures the whole picture it is shown.
pub(crate) struct Measuring {
    /// Below its layer: `stages[0].ops[2]`, a group's `….ops[2].ops[0]`.
    pub path: String,
    /// A digest of what its measurement is made of beside the layer's input:
    /// the spaces and ops before it, and what of the op itself the
    /// measurement depends on. Nothing after it, and not a group's mask or
    /// opacity, which change nothing the op is shown.
    pub made_of: [u8; 32],
}

/// Every [`Measuring`] op of a one-layer `grade` (a graph node's) that runs,
/// in order; `None` where something else measures too (a mask's whole-frame
/// refine), which no kept value stands for.
pub(crate) fn measuring(grade: &Grade) -> Result<Option<Vec<Measuring>>, serde_json::Error> {
    fn walk(
        ops: &[GradeOp],
        prefix: &str,
        before: &mut Sha256,
        out: &mut Vec<Measuring>,
    ) -> Result<(), serde_json::Error> {
        for (oi, op) in ops.iter().enumerate() {
            let path = format!("{prefix}.ops[{oi}]");
            if let Some((_, measured_with)) = measured_by(op) {
                let mut of = before.clone();
                of.update(serde_json::to_vec(&measured_with)?);
                out.push(Measuring {
                    path: path.clone(),
                    made_of: of.finalize().into(),
                });
            }
            if let GradeOp::Masked { ops, .. } = op {
                walk(ops, &path, &mut before.clone(), out)?;
            }
            before.update(serde_json::to_vec(op)?);
        }
        Ok(())
    }
    let mut found = Vec::new();
    for layer in grade
        .layers
        .iter()
        .filter(|l| l.enabled && l.opacity != 0.0)
    {
        let mut before = Sha256::new();
        for (si, stage) in layer.stages.iter().enumerate() {
            before.update(serde_json::to_vec(&stage.space)?);
            walk(
                &stage.ops,
                &format!("stages[{si}]"),
                &mut before,
                &mut found,
            )?;
        }
    }
    // The count a reach reports, whatever the frame.
    let all = grade_reach_held(grade, "grade", 1, 1, None).measured.len();
    Ok((found.len() == all).then_some(found))
}

/// What `op` measures of the picture it is shown, and the op cut down to what
/// that measurement depends on: a Dehaze's light on its patch, a Denoise's
/// noise on its reach and on which planes it denoises.
fn measured_by(op: &GradeOp) -> Option<(&'static str, GradeOp)> {
    match op {
        GradeOp::Denoise(d) => {
            let on = |strength: f32| if strength > 0.0 { 1.0 } else { 0.0 };
            let with = Denoise {
                luminance: on(d.luminance),
                luminance_detail: 0.0,
                colour: on(d.colour),
                colour_detail: 0.0,
                reach: d.reach,
            };
            Some((denoise_measures(d)?, GradeOp::Denoise(with)))
        }
        GradeOp::Dehaze(d) => {
            let with = Dehaze {
                amount: 1.0,
                radius: d.radius,
                smoothing: None,
            };
            Some((dehaze_measures(d)?, GradeOp::Dehaze(with)))
        }
        _ => None,
    }
}

pub(crate) fn denoise_measures(d: &Denoise) -> Option<&'static str> {
    (d.luminance > 0.0 || d.colour > 0.0).then_some("Denoise: the noise it estimates")
}

fn dehaze_measures(d: &Dehaze) -> Option<&'static str> {
    (d.amount != 0.0).then_some("Dehaze: the atmospheric light")
}

/// How far a grade reads past the pixel it writes (Pass 129): what a
/// region's margin has to hold for the region to be the full render cut.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct GradeReach {
    /// In the frame's pixels. Stages and layers run one after another, so
    /// their windows add; a layer's mask reads the layer's input beside its
    /// stages, so the wider of the mask and the stages counts.
    pub pixels: usize,
    /// Every operation that runs and measures what it is shown, by field:
    /// `"grade.layers[0].stages[1].ops[2]: Denoise: the noise it estimates"`.
    pub measured: Vec<String>,
}

/// [`grade_reach_held`] with nothing held.
#[cfg(test)]
pub(crate) fn grade_reach(grade: &Grade, prefix: &str, width: u32, height: u32) -> GradeReach {
    grade_reach_held(grade, prefix, width, height, None)
}

/// [`GradePlan::reach_held`] from the request's own grade on a `width ×
/// height` frame, without planning it: no LUT or raster is read and nothing
/// is refused, so a host can ask on every edit (Pass 129's `region_reach`).
/// Every pixel conversion is the planner's own. A mask's refine whose plane `held` holds (E62) reaches only past
/// it.
pub(crate) fn grade_reach_held(
    grade: &Grade,
    prefix: &str,
    width: u32,
    height: u32,
    held: Option<&crate::held::HeldMeasurements>,
) -> GradeReach {
    fn window(
        op: &GradeOp,
        width: u32,
        height: u32,
        field: &str,
        held: Option<&crate::held::HeldMeasurements>,
    ) -> usize {
        let shorter = width.min(height);
        let own = match op {
            GradeOp::Qualifier { key, .. } => key.blur_radius as usize * 3,
            GradeOp::Tone(t) => t
                .base
                .map_or(0, |b| PlannedBase::of(&b, width, height).reach()),
            GradeOp::LocalContrast(v) => detail::local_contrast_reach(v, shorter),
            GradeOp::Sharpen(s) => detail::sharpen_reach(s),
            GradeOp::Defringe(d) => detail::edge_reach(d.edges.sigma_px(shorter)),
            GradeOp::Denoise(d) => denoise::window(d, width as usize, height as usize),
            GradeOp::Dehaze(d) => detail::dehaze_window(d, shorter),
            GradeOp::Halation(h) => crate::color::glow::halation_reach(h, shorter),
            GradeOp::Bloom(b) => crate::color::glow::bloom_reach(b, shorter),
            GradeOp::GaussianBlur(g) => detail::gaussian_reach(g.sigma),
            GradeOp::HighPass(h) => detail::gaussian_reach(h.sigma),
            GradeOp::MotionBlur(m) => detail::motion_reach(m.distance),
            GradeOp::Masked { mask, ops, .. } => in_sequence(
                ops.iter()
                    .enumerate()
                    .map(|(oi, op)| window(op, width, height, &format!("{field}.ops[{oi}]"), held)),
            )
            .max(mask_run::support_of_held(
                mask,
                width,
                height,
                &format!("{field}.mask"),
                held,
            )),
            _ => 0,
        };
        match op.smoothing() {
            // Only the radius reaches; the rest of the plan is the op's.
            Some(s) if s.strength > 0.0 => own.saturating_add(crate::color::smoothing::reach(
                &crate::color::smoothing::plan(
                    s,
                    crate::color::smoothing::Parts::LuminanceAndChroma,
                    false,
                    shorter as usize,
                ),
            )),
            _ => own,
        }
    }
    fn measured(ops: &[GradeOp], field: &str, out: &mut Vec<String>) {
        for (oi, op) in ops.iter().enumerate() {
            let field = format!("{field}.ops[{oi}]");
            if let Some((what, _)) = measured_by(op) {
                out.push(format!("{field}: {what}"));
            }
            if let GradeOp::Masked { mask, ops, .. } = op {
                out.extend(mask.whole_frame_refines(&format!("{field}.mask")));
                measured(ops, &field, out);
            }
        }
    }
    let mut pixels = 0usize;
    let mut names = Vec::new();
    for (li, layer) in grade.layers.iter().enumerate() {
        if !layer.enabled || layer.opacity == 0.0 {
            continue;
        }
        let stages = in_sequence(layer.stages.iter().enumerate().map(|(si, s)| {
            in_sequence(s.ops.iter().enumerate().map(|(oi, op)| {
                window(
                    op,
                    width,
                    height,
                    &format!("{prefix}.layers[{li}].stages[{si}].ops[{oi}]"),
                    held,
                )
            }))
        }));
        let mask = layer.mask.as_ref().map_or(0, |m| {
            mask_run::support_of_held(
                m,
                width,
                height,
                &format!("{prefix}.layers[{li}].mask"),
                held,
            )
        });
        pixels = pixels.saturating_add(stages.max(mask));
        if let Some(m) = &layer.mask {
            names.extend(m.whole_frame_refines(&format!("{prefix}.layers[{li}].mask")));
        }
        for (si, stage) in layer.stages.iter().enumerate() {
            measured(
                &stage.ops,
                &format!("{prefix}.layers[{li}].stages[{si}]"),
                &mut names,
            );
        }
    }
    GradeReach {
        pixels,
        measured: names,
    }
}

/// Curves with their tangents already computed.
pub struct PlannedCurves {
    pub(crate) master: Option<Spline>,
    pub(crate) red: Option<Spline>,
    pub(crate) green: Option<Spline>,
    pub(crate) blue: Option<Spline>,
    pub(crate) luma_vs_saturation: Option<Spline>,
    pub(crate) hue_vs_saturation: Option<Spline>,
    pub(crate) hue_vs_hue: Option<Spline>,
    pub(crate) hue_vs_luma: Option<Spline>,
    pub(crate) saturation_vs_saturation: Option<Spline>,
    /// `Curves::refine_saturation`, `None` when it is 1 (or absent): the
    /// master curve then runs per channel exactly as it always has.
    pub(crate) refine: Option<f32>,
    summary: String,
}

impl PlannedCurves {
    /// Nothing left to run: every curve absent, or dropped at plan time as
    /// an identity.
    fn is_identity(&self) -> bool {
        [
            &self.master,
            &self.red,
            &self.green,
            &self.blue,
            &self.luma_vs_saturation,
            &self.hue_vs_saturation,
            &self.hue_vs_hue,
            &self.hue_vs_luma,
            &self.saturation_vs_saturation,
        ]
        .iter()
        .all(|c| c.is_none())
    }
}

/// A parametric curve and the master curve its sliders build.
pub struct PlannedParametric {
    pub(crate) op: ParametricCurve,
    pub(crate) spline: Spline,
}

/// Resolve every operation. Reads LUT files (refusal by `Io`, before any pixel
/// is decoded into the working space), parses them, builds the white-balance
/// matrices and the curve tangents, and refuses whatever the channel count
/// makes meaningless now that it is known for certain.
///
/// `hdr` is what the working space's `1.0` means in cd/m² when the pipeline
/// has one (an HDR source with `hdr` set, a tone map, an expansion); a stage
/// in `Rec2100Pq` / `Rec2100Hlg` needs it and is refused without it.
/// Resolve every layer. Reads LUT files and raster masks (refusal by `Io`,
/// before any pixel is decoded into the working space), parses them, builds
/// the white-balance matrices and the curve tangents, and refuses whatever the
/// channel count and the frame's geometry make meaningless now that both are
/// known for certain.
///
/// `hdr` is what the working space's `1.0` means in cd/m² when the pipeline
/// has one (an HDR source with `hdr` set, a tone map, an expansion); a stage
/// or a mask in `Rec2100Pq` / `Rec2100Hlg` needs it and is refused without it.
///
/// `width` and `height` are the geometry the grade will see — the source's,
/// since the grade runs before any resample.
#[cfg(test)]
pub(crate) fn plan(
    grade: &Grade,
    grey: bool,
    hdr: Option<HdrScale>,
    width: u32,
    height: u32,
    cap: Cap<'_>,
) -> Result<GradePlan, PixlError> {
    plan_at(grade, "grade", grey, hdr, width, height, cap, None)
}

/// Where a parsed `.cube` is kept from render to render: the caller's cache,
/// and the resources its path is identified with. `None` parses it each time.
pub(crate) type Luts<'a> = Option<(&'a RenderCache, &'a Resources)>;

/// [`plan`], with refusals named under `prefix` (`sdr.grade` for the SDR
/// rendition's look).
#[expect(clippy::too_many_arguments)]
pub(crate) fn plan_at(
    grade: &Grade,
    prefix: &str,
    grey: bool,
    hdr: Option<HdrScale>,
    width: u32,
    height: u32,
    cap: Cap<'_>,
    luts: Luts<'_>,
) -> Result<GradePlan, PixlError> {
    let mut layers = Vec::with_capacity(grade.layers.len());
    for (li, layer) in grade.layers.iter().enumerate() {
        let field = format!("{prefix}.layers[{li}]");
        let mask = match &layer.mask {
            None => None,
            Some(m) => Some(mask_run::plan(
                m,
                &format!("{field}.mask"),
                width,
                height,
                grey,
                hdr,
                cap,
            )?),
        };
        let blend = plan_blend(&layer.blend, &format!("{field}.blend"), grey, hdr)?;

        let mut stages = Vec::with_capacity(layer.stages.len());
        for (si, stage) in layer.stages.iter().enumerate() {
            stages.push(plan_stage(
                stage,
                &format!("{field}.stages[{si}]"),
                grey,
                hdr,
                width,
                height,
                cap,
                luts,
            )?);
        }
        layers.push(LayerPlan {
            name: layer.name.clone(),
            enabled: layer.enabled,
            opacity: layer.opacity,
            mask,
            blend,
            stages,
        });
    }
    Ok(GradePlan {
        layers,
        guard: None,
    })
}

/// A bare space, planned as a stage with no operations: the way in and out
/// of `space` for work that is not a grade (`ConvertRequest::retouch`).
/// Refusals name `field`.
pub(crate) fn plan_space(
    space: &GradeSpace,
    field: &str,
    grey: bool,
    hdr: Option<HdrScale>,
) -> Result<StagePlan, PixlError> {
    let stage = GradeStage {
        space: space.clone(),
        ops: Vec::new(),
    };
    plan_stage(&stage, field, grey, hdr, 1, 1, Cap::NONE, None)
}

/// Into a stage's space from the working space: its move, or for an HDR
/// stage the transfer function. Nothing for the working space itself.
pub(crate) fn enter_stage(
    stage: &StagePlan,
    buf: &mut [f32],
    channels: u8,
    threads: usize,
) -> Result<(), PixlError> {
    if let Some(moves) = &stage.moves {
        moves.enter.apply(buf, threads)?;
    } else if let Some((transfer, scale)) = stage.hdr {
        into_hdr_signal(buf, channels, transfer, scale, threads)?;
    }
    Ok(())
}

/// The inverse of [`enter_stage`].
pub(crate) fn leave_stage(
    stage: &StagePlan,
    buf: &mut [f32],
    channels: u8,
    threads: usize,
) -> Result<(), PixlError> {
    if let Some(moves) = &stage.moves {
        moves.leave.apply(buf, threads)?;
    } else if let Some((transfer, scale)) = stage.hdr {
        out_of_hdr_signal(buf, channels, transfer, scale, threads)?;
    }
    Ok(())
}

pub(crate) fn plan_blend(
    blend: &Blend,
    field: &str,
    grey: bool,
    hdr: Option<HdrScale>,
) -> Result<BlendPlan, PixlError> {
    // `Normal` ignores its first argument, so there is nothing to bring into a
    // space and no transform to pay for.
    if blend.mode == BlendMode::Normal {
        return Ok(BlendPlan {
            mode: BlendMode::Normal,
            moves: None,
            hdr: None,
            domain: None,
            clamp_inputs: false,
            description: "normal".to_string(),
        });
    }
    // A whole-colour mode blends a triple; a grey image has none to blend.
    if grey && blend.mode.is_nonseparable() {
        return Err(PixlError::unsupported(
            "blend mode on a grey image",
            format!(
                "{field}.mode: {} blends a whole colour (its hue, saturation or luminosity), and this image has one channel — name a separable mode, or give the image three channels in pixel.channels",
                blend.mode.name()
            ),
        ));
    }
    let (moves, stage_hdr, domain) = match &blend.space {
        GradeSpace::LinearWorking => (None, None, None),
        GradeSpace::Encoded {
            space,
            intent,
            black_point_compensation,
        } => {
            if !space.holds_channels(grey) {
                return Err(PixlError::color(
                    "blend space",
                    format!(
                        "{field}.space: {} does not describe a {}-channel image; pick a space with the image's channel count, or set pixel.channels",
                        space.name(),
                        if grey { 1 } else { 3 }
                    ),
                ));
            }
            match space.hdr_transfer() {
                Some(transfer) => {
                    let Some(scale) = hdr else {
                        return Err(PixlError::unsupported(
                            "blend in an hdr space",
                            format!(
                                "{field}.space: {} needs the working space's white in cd/m², which only an HDR pipeline has; this conversion is SDR throughout",
                                space.name()
                            ),
                        ));
                    };
                    (None, Some((transfer, scale)), None)
                }
                None => match hdr.and_then(|h| h.tones()) {
                    // An SDR encoding inside an HDR pipeline with headroom:
                    // everything above 1.0 there is a highlight, by design,
                    // and a 0..=1 formula would have to throw it away. The
                    // four display-range modes read the effects' tone scale
                    // instead (Pass 77), in the space's own primaries.
                    Some(tones) if blend.mode.needs_display_range() => {
                        let (into, out_of) = if grey {
                            (None, None)
                        } else {
                            let Some(p) = hdr::primaries_of_space(space) else {
                                return Err(PixlError::unsupported(
                                    "blend mode above display white",
                                    format!(
                                        "{field}.space: in this HDR pipeline {} reads each channel's linear light on PQ's scale, in the blend space's primaries, and {} names none — blend in a named space, or in Rec2100Pq or Rec2100Hlg",
                                        blend.mode.name(),
                                        space.name()
                                    ),
                                ));
                            };
                            let from = pixlrgb::PRIMARIES_XY;
                            if p == from {
                                (None, None)
                            } else {
                                let into = pixlrgb::into_primaries(p);
                                let f32s = |m: hdr::Mat3| m.map(|r| r.map(|x| x as f32));
                                (Some(f32s(into)), Some(f32s(hdr::invert(&into))))
                            }
                        };
                        (
                            None,
                            None,
                            Some(BlendDomain {
                                into,
                                out_of,
                                tones,
                            }),
                        )
                    }
                    _ => (
                        Some(SpaceMoves::new(
                            space,
                            grey,
                            *intent,
                            *black_point_compensation,
                        )?),
                        None,
                        None,
                    ),
                },
            }
        }
    };
    Ok(BlendPlan {
        mode: blend.mode,
        clamp_inputs: blend.mode.needs_display_range() && (moves.is_some() || domain.is_some()),
        moves,
        hdr: stage_hdr,
        description: match &domain {
            Some(d) => format!(
                "{} in {}'s primaries, {}",
                blend.mode.name(),
                blend.space.name(),
                d.tones.describe()
            ),
            None => format!("{} in {}", blend.mode.name(), blend.space.name()),
        },
        domain,
    })
}

#[expect(clippy::too_many_arguments)]
fn plan_stage(
    stage: &GradeStage,
    stage_field: &str,
    grey: bool,
    hdr: Option<HdrScale>,
    width: u32,
    height: u32,
    cap: Cap<'_>,
    luts: Luts<'_>,
) -> Result<StagePlan, PixlError> {
    let mut stage_hdr = None;
    let (moves, luma, luma_assumed) = match &stage.space {
        GradeSpace::LinearWorking => (
            None,
            if grey {
                [1.0, 0.0, 0.0]
            } else {
                pixlrgb::luma()
            },
            false,
        ),
        GradeSpace::Encoded {
            space,
            intent,
            black_point_compensation,
        } => {
            if !space.holds_channels(grey) {
                return Err(PixlError::color(
                    "grade space",
                    format!(
                        "{stage_field}.space: {} does not describe a {}-channel image; pick a space with the image's channel count, or set pixel.channels",
                        space.name(),
                        if grey { 1 } else { 3 }
                    ),
                ));
            }
            let (luma, assumed) = if grey {
                ([1.0, 0.0, 0.0], false)
            } else {
                match hdr::luma_weights(space) {
                    Some(w) => (w, false),
                    // A caller-supplied profile's primaries are not read
                    // out of lcms2; BT.709 is wrong for a wide-gamut one
                    // and the report line says so.
                    None => (BT709, true),
                }
            };
            if let Some(transfer) = space.hdr_transfer() {
                // PQ/HLG have no profile: the stage is entered and left by
                // the transfer function, which needs to know what a
                // working-space 1.0 is in cd/m².
                let Some(scale) = hdr else {
                    return Err(PixlError::unsupported(
                        "grade stage in an hdr space",
                        format!(
                            "{stage_field}.space: {} needs the working space's white in cd/m², which only an HDR pipeline has — a PQ/HLG source with hdr set, a ToneMap or an Expand; this conversion is SDR throughout",
                            space.name()
                        ),
                    ));
                };
                stage_hdr = Some((transfer, scale));
                (None, luma, assumed)
            } else {
                (
                    Some(SpaceMoves::new(
                        space,
                        grey,
                        *intent,
                        *black_point_compensation,
                    )?),
                    luma,
                    assumed,
                )
            }
        }
    };

    let mut ops = Vec::with_capacity(stage.ops.len());
    for (oi, op) in stage.ops.iter().enumerate() {
        let field = format!("{stage_field}.ops[{oi}]");
        ops.push(plan_op(
            op,
            &field,
            &stage.space,
            grey,
            hdr,
            width,
            height,
            cap,
            luts,
        )?);
    }
    Ok(StagePlan {
        space: stage.space.clone(),
        moves,
        hdr: stage_hdr,
        luma,
        luma_assumed,
        tones: hdr.and_then(|h| h.tones()),
        ops,
    })
}

fn grey_refusal(field: &str, what: &str) -> PixlError {
    PixlError::unsupported(
        "grade on a single-channel image",
        format!(
            "{field}: {what} has no meaning on one channel — set pixel.channels to 3, or remove the operation"
        ),
    )
}

/// A colour stated in `space`, as the stage's values: out of `space` into the
/// linear working space (relative colorimetric, no black point
/// compensation; a PQ/HLG space through its transfer function at the
/// pipeline's white), then into the stage's space exactly as the stage
/// enters it. One channel: the (neutral) colour's one value, in all three
/// slots.
fn colour_for_stage(
    colour: Rgb,
    space: &ColourSpaceRef,
    stage: &GradeSpace,
    grey: bool,
    hdr: Option<HdrScale>,
    field: &str,
) -> Result<[f32; 3], PixlError> {
    let hdr_refusal = |what: &str| {
        PixlError::unsupported(
            "colour in an hdr space",
            format!(
                "{field}: {what} needs the working space's white in cd/m², which only an HDR pipeline has — a PQ/HLG source with hdr set, a ToneMap or an Expand"
            ),
        )
    };
    let ch: u8 = if grey { 1 } else { 3 };
    if grey && !(colour.r == colour.g && colour.g == colour.b) {
        return Err(PixlError::invalid(
            &format!("{field}.colour"),
            "a single-channel image takes only a neutral colour (r = g = b) — set pixel.channels to 3 for a coloured one",
        ));
    }
    // Into the linear working space.
    let mut v: Vec<f32> = if grey {
        vec![colour.r]
    } else {
        vec![colour.r, colour.g, colour.b]
    };
    if let Some(transfer) = space.hdr_transfer() {
        let scale =
            hdr.ok_or_else(|| hdr_refusal(&format!("{} as the colour's space", space.name())))?;
        out_of_hdr_signal(&mut v, ch, transfer, scale, 1)?;
    } else if grey && !space.is_grey() && !space.is_log() {
        // A neutral stated in an RGB space: its linear value is any channel's.
        let mut rgb = [colour.r, colour.g, colour.b];
        SpaceMoves::new(space, false, RenderingIntent::RelativeColorimetric, false)?
            .leave
            .apply(&mut rgb, 1)?;
        v = vec![rgb[1]];
    } else if !grey && space.is_grey() {
        let mut g = [colour.r];
        SpaceMoves::new(space, true, RenderingIntent::RelativeColorimetric, false)?
            .leave
            .apply(&mut g, 1)?;
        v = vec![g[0]; 3];
    } else {
        SpaceMoves::new(space, grey, RenderingIntent::RelativeColorimetric, false)?
            .leave
            .apply(&mut v, 1)?;
    }
    // Into the stage's space.
    match stage {
        GradeSpace::LinearWorking => {}
        GradeSpace::Encoded {
            space: s,
            intent,
            black_point_compensation,
        } => match s.hdr_transfer() {
            Some(transfer) => {
                let scale = hdr.ok_or_else(|| hdr_refusal(&format!("a {} stage", s.name())))?;
                into_hdr_signal(&mut v, ch, transfer, scale, 1)?;
            }
            None => SpaceMoves::new(s, grey, *intent, *black_point_compensation)?
                .enter
                .apply(&mut v, 1)?,
        },
    }
    Ok(if grey { [v[0]; 3] } else { [v[0], v[1], v[2]] })
}

/// A per-channel triple has to be one value on a single-channel image.
fn grey_triple(field: &str, v: Rgb) -> Result<f32, PixlError> {
    if v.r != v.g || v.g != v.b {
        return Err(PixlError::invalid(
            field,
            format!(
                "a single-channel image has one channel, so the three components must be equal, got {v:?}"
            ),
        ));
    }
    Ok(v.r)
}

fn plan_primary(p: &Primary, field: &str, grey: bool) -> Result<(), PixlError> {
    if grey {
        if p.touches_chroma() {
            return Err(grey_refusal(field, "saturation or hue"));
        }
        grey_triple(&format!("{field}.lift"), p.lift)?;
        grey_triple(&format!("{field}.gamma"), p.gamma)?;
        grey_triple(&format!("{field}.gain"), p.gain)?;
    }
    Ok(())
}

/// An op, planned; wrapped in its adjustment smoothing (Pass 94a) when it
/// states one with a strength above 0 (at 0 the op's bytes are its own).
#[expect(clippy::too_many_arguments)]
fn plan_op(
    op: &GradeOp,
    field: &str,
    space: &GradeSpace,
    grey: bool,
    hdr: Option<HdrScale>,
    width: u32,
    height: u32,
    cap: Cap<'_>,
    luts: Luts<'_>,
) -> Result<PlannedOp, PixlError> {
    let planned = plan_one(op, field, space, grey, hdr, width, height, cap, luts)?;
    Ok(match op.smoothing() {
        Some(s) if s.strength > 0.0 => PlannedOp::Smoothed {
            op: Box::new(planned),
            plan: crate::color::smoothing::plan(
                s,
                match op {
                    GradeOp::Dehaze(_) => crate::color::smoothing::Parts::Chroma,
                    GradeOp::HslBands(_) | GradeOp::PerceptualHsl(_) => {
                        crate::color::smoothing::Parts::Decision
                    }
                    _ => crate::color::smoothing::Parts::LuminanceAndChroma,
                },
                matches!(op, GradeOp::Dehaze(d) if d.amount > 0.0),
                width.min(height) as usize,
            ),
        },
        _ => planned,
    })
}

#[expect(clippy::too_many_arguments)]
fn plan_one(
    op: &GradeOp,
    field: &str,
    space: &GradeSpace,
    grey: bool,
    hdr: Option<HdrScale>,
    width: u32,
    height: u32,
    cap: Cap<'_>,
    luts: Luts<'_>,
) -> Result<PlannedOp, PixlError> {
    Ok(match op {
        GradeOp::Masked { mask, opacity, ops } => {
            let plan = mask_run::plan(
                mask,
                &format!("{field}.mask"),
                width,
                height,
                grey,
                hdr,
                cap,
            )?;
            let mut inner = Vec::with_capacity(ops.len());
            for (i, op) in ops.iter().enumerate() {
                inner.push(plan_op(
                    op,
                    &format!("{field}.ops[{i}]"),
                    space,
                    grey,
                    hdr,
                    width,
                    height,
                    cap,
                    luts,
                )?);
            }
            PlannedOp::Masked {
                mask: Box::new(plan),
                opacity: *opacity,
                ops: inner,
            }
        }
        GradeOp::Lut {
            lut: source,
            amount,
            out_of_domain,
        } => {
            let name = match source {
                LutRef::Path(path) => std::path::Path::new(path)
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
                    .unwrap_or_else(|| path.clone()),
                LutRef::Cube(_) => "inline".to_string(),
            };
            // A parsed table is kept under its file's identity, taken before
            // the file is read so that one changed meanwhile is read again, or
            // under the digest of its text.
            let kept = luts.map(|(cache, resources)| {
                let (kind, said, outside) = match source {
                    LutRef::Path(path) => {
                        let names = [(Some("Path".to_string()), path.clone())];
                        ("Lut.path", path, cache.outside(&names, resources))
                    }
                    LutRef::Cube(text) => ("Lut.cube", text, Vec::new()),
                };
                let (full, span) = (Rational::raw(1, 1), RenderSpan::Instant);
                let said = said.as_bytes();
                let key = NodeKey::of(kind, said, &outside, &[], None, full, span, None, 0, None);
                (cache, key)
            });
            let held = kept.and_then(|(cache, key)| cache.state(&key)?.downcast::<Lut>().ok());
            let lut = match held {
                Some(lut) => lut,
                None => {
                    let read;
                    let text = match source {
                        LutRef::Path(path) => {
                            read = std::fs::read_to_string(path)
                                .map_err(|e| PixlError::io(path, e))?;
                            &read
                        }
                        LutRef::Cube(text) => text,
                    };
                    let lut = Arc::new(lut::parse_cube(text, &format!("{field}.lut"))?);
                    if let Some((cache, key)) = kept {
                        let bytes = std::mem::size_of_val(lut.table.as_slice());
                        cache.put_state(key, lut.clone(), bytes);
                    }
                    lut
                }
            };
            // A domain the apply cannot divide by is refused here, by the
            // op's field, whether or not the op goes on to run.
            lut::axes_of(&lut).map_err(|e| match e {
                PixlError::InvalidRequest { detail, .. } => {
                    PixlError::invalid(&format!("{field}.lut"), detail)
                }
                other => other,
            })?;
            if grey && matches!(lut.kind, LutKind::Cube3d { .. }) {
                return Err(grey_refusal(field, "a 3D LUT"));
            }
            if *out_of_domain == OutOfDomain::ScaleHeadroom {
                // Read off the table, so it is a plan-time refusal: the
                // field to change is this one, not the file.
                lut::headroom_scale(&lut).map_err(|e| match e {
                    PixlError::InvalidRequest { detail, .. } => {
                        PixlError::invalid(&format!("{field}.out_of_domain"), detail)
                    }
                    other => other,
                })?;
            }
            PlannedOp::Lut {
                lut,
                amount: *amount,
                out_of_domain: *out_of_domain,
                name,
            }
        }
        GradeOp::Primary(p) => {
            plan_primary(p, field, grey)?;
            PlannedOp::Primary(*p)
        }
        GradeOp::Qualifier {
            key, correction, ..
        } => {
            if grey && (key.hue.is_some() || key.saturation.is_some()) {
                return Err(grey_refusal(
                    &format!("{field}.key"),
                    "a hue or saturation band",
                ));
            }
            plan_primary(correction, &format!("{field}.correction"), grey)?;
            // Against the frame, not whatever buffer the op later runs over:
            // a region or a cropped group must accept exactly what the full
            // render accepts.
            if key.blur_radius > width.min(height) / 2 {
                return Err(PixlError::invalid(
                    &format!("{field}.key.blur_radius"),
                    format!(
                        "{} exceeds half the frame's shorter side ({width}x{height}); lower it",
                        key.blur_radius
                    ),
                ));
            }
            PlannedOp::Qualifier {
                key: *key,
                correction: *correction,
            }
        }
        GradeOp::Tone(t) => PlannedOp::Tone(*t, t.base.map(|b| PlannedBase::of(&b, width, height))),
        GradeOp::WhiteBalance(wb) => {
            if grey {
                return Err(grey_refusal(field, "white balance"));
            }
            let primaries = match space {
                GradeSpace::LinearWorking
                | GradeSpace::Encoded {
                    space: ColourSpaceRef::LinearPixlRgb,
                    ..
                } => Some(pixlrgb::PRIMARIES_XY),
                GradeSpace::Encoded {
                    space: ColourSpaceRef::LinearSrgb,
                    ..
                } => hdr::primaries_of_code(1),
                _ => None,
            };
            let Some(primaries) = primaries else {
                return Err(PixlError::unsupported(
                    "white balance in an encoded space",
                    format!(
                        "{field}: a chromatic adaptation needs linear light with known primaries — run it in a GradeSpace::LinearWorking stage"
                    ),
                ));
            };
            PlannedOp::WhiteBalance {
                wb: *wb,
                matrix: white_balance_matrix(wb, primaries),
            }
        }
        GradeOp::Vibrance(v) => {
            if grey {
                return Err(grey_refusal(field, "vibrance"));
            }
            PlannedOp::Vibrance(*v)
        }
        GradeOp::LumaPrimary(l) => PlannedOp::LumaPrimary(*l),
        GradeOp::GainBalance(gb) => {
            if grey {
                return Err(grey_refusal(field, "a gain balance"));
            }
            let primaries = match space {
                GradeSpace::LinearWorking => Some(pixlrgb::PRIMARIES_XY),
                GradeSpace::Encoded { space, .. } => hdr::primaries_of_space(space),
            };
            let Some(primaries) = primaries else {
                return Err(PixlError::unsupported(
                    "gain balance without known primaries",
                    format!(
                        "{field}: the gains are the stated white's in the stage's RGB, and PIXL does not know the primaries of {} — run it in a stage PIXL names (Srgb, DisplayP3, Rec2020, PixlRgb, …)",
                        space.name()
                    ),
                ));
            };
            let Some(gains) = gain_balance_gains(gb, primaries) else {
                // The tint-free white inside the primaries means the tint
                // took it out.
                let untinted = GainBalance { tint: 0.0, ..*gb };
                let at = if gb.tint != 0.0 && gain_balance_gains(&untinted, primaries).is_some() {
                    "tint"
                } else {
                    "temperature_kelvin"
                };
                return Err(PixlError::invalid(
                    &format!("{field}.{at}"),
                    format!(
                        "{:.0} K, tint {:+.4} names a white outside {}'s primaries (a channel at or below 0), which no gain can balance — move it toward 6504 K and tint 0, or grade in a wider stage",
                        gb.temperature_kelvin,
                        gb.tint,
                        space.name()
                    ),
                ));
            };
            PlannedOp::GainBalance { op: *gb, gains }
        }
        GradeOp::Curves(c) => {
            if grey
                && (c.red.is_some()
                    || c.green.is_some()
                    || c.blue.is_some()
                    || c.luma_vs_saturation.is_some()
                    || c.hue_vs_saturation.is_some()
                    || c.hue_vs_hue.is_some()
                    || c.hue_vs_luma.is_some()
                    || c.saturation_vs_saturation.is_some())
            {
                return Err(grey_refusal(
                    field,
                    "a per-channel, saturation or hue curve",
                ));
            }
            // Points above 1 shape values that exist only where the stage's
            // values exceed 1 by design; in a display-referred stage of an
            // SDR pipeline (or a PQ/HLG signal) there is nothing up there.
            // A log space (E73) carries every highlight above its white,
            // up to its encoding's top (ACEScct 1.468 at 65504).
            let above_one = space.is_linear_light()
                || space.is_log()
                || (matches!(space, GradeSpace::Encoded { space, .. } if space.hdr_transfer().is_none())
                    && hdr.is_some_and(|h| h.has_headroom()));
            if !above_one && let Some((point, x)) = c.first_point_above_one() {
                return Err(PixlError::invalid(
                    &format!("{field}.{point}"),
                    format!(
                        "must be within 0..=1 in {}, whose values stop at 1, got {x} — a curve reaches above 1 only in a linear stage (LinearWorking, Encoded {{ LinearSrgb }}, Encoded {{ LinearDisplayP3 }}, Encoded {{ LinearPixlRgb }}), in a log stage (AcesCct, DavinciIntermediate, PixlLog) or in an SDR stage of an HDR pipeline",
                        space.name()
                    ),
                ));
            }
            PlannedOp::Curves(Box::new(plan_curves(c)))
        }
        GradeOp::HslBands(h) => {
            if grey {
                return Err(grey_refusal(field, "an HSL band"));
            }
            PlannedOp::HslBands(*h)
        }
        GradeOp::PerceptualHsl(h) => {
            if grey {
                return Err(grey_refusal(field, "a perceptual HSL band"));
            }
            PlannedOp::PerceptualHsl(
                Box::new(crate::color::perceptual::Planned::new(h.bands())),
                *h,
            )
        }
        GradeOp::Cdl(c) => {
            if grey {
                if c.saturation != 1.0 {
                    return Err(grey_refusal(&format!("{field}.saturation"), "saturation"));
                }
                grey_triple(&format!("{field}.slope"), c.slope)?;
                grey_triple(&format!("{field}.offset"), c.offset)?;
                grey_triple(&format!("{field}.power"), c.power)?;
            }
            PlannedOp::Cdl(*c)
        }
        GradeOp::Denoise(d) => {
            if grey && d.colour != 0.0 {
                return Err(grey_refusal(&format!("{field}.colour"), "colour noise"));
            }
            PlannedOp::Denoise(*d)
        }
        GradeOp::Sharpen(v) => PlannedOp::Sharpen(*v),
        GradeOp::LocalContrast(v) => {
            PlannedOp::LocalContrast(*v, detail::local_contrast_reach(v, width.min(height)))
        }
        GradeOp::Dehaze(v) => {
            if grey {
                return Err(grey_refusal(field, "dehaze"));
            }
            PlannedOp::Dehaze(*v)
        }
        GradeOp::Vignette(v) => {
            // A mix toward white means white is 1.0; in an SDR stage of an
            // HDR pipeline with headroom it is not.
            if v.style == VignetteStyle::PaintOverlay
                && hdr.is_some_and(|h| h.has_headroom())
                && space.is_display_referred()
            {
                return Err(PixlError::unsupported(
                    "display-referred operation above display white",
                    format!(
                        "{field}.style: a paint overlay mixes toward black or white at 0 and 1, and in this HDR pipeline {} carries the highlights above 1.0 — use VignetteStyle::Exposure, or run it where the values stop at 1",
                        space.name()
                    ),
                ));
            }
            // Colour priority holds a lightening at white, 1.0; in a
            // pipeline with headroom, white is not where values stop.
            if v.style == VignetteStyle::ColourPriority
                && v.amount > 0.0
                && hdr.is_some_and(|h| h.has_headroom())
            {
                return Err(PixlError::unsupported(
                    "display-referred operation above display white",
                    format!(
                        "{field}.style: colour priority holds a lightened pixel's largest channel at white (1.0), and this HDR pipeline carries highlights above it — use VignetteStyle::Exposure, or darken (a negative amount)"
                    ),
                ));
            }
            PlannedOp::Vignette(*v)
        }
        GradeOp::ParametricCurve(p) => PlannedOp::ParametricCurve(Box::new(PlannedParametric {
            op: *p,
            spline: Spline::new(&Curve { points: p.points() }),
        })),
        GradeOp::Grain(v) => {
            if grey && v.chroma.amount != 0.0 {
                return Err(grey_refusal(
                    &format!("{field}.chroma.amount"),
                    "a colour grain",
                ));
            }
            PlannedOp::Grain(v.clone())
        }
        GradeOp::Halation(h) => PlannedOp::Halation {
            colour: colour_for_stage(h.colour, &h.space, space, grey, hdr, field)?,
            reach: crate::color::glow::halation_reach(h, width.min(height)),
            op: h.clone(),
        },
        GradeOp::Bloom(b) => PlannedOp::Bloom {
            colour: colour_for_stage(b.colour, &b.space, space, grey, hdr, field)?,
            reach: crate::color::glow::bloom_reach(b, width.min(height)),
            op: b.clone(),
        },
        GradeOp::Density(d) => {
            if grey {
                return Err(grey_refusal(field, "colour density"));
            }
            PlannedOp::Density(
                Box::new(crate::color::perceptual::PlannedDensity::new(d)),
                *d,
            )
        }
        GradeOp::Levels(v) => PlannedOp::Levels(*v),
        GradeOp::Threshold(v) => PlannedOp::Threshold(*v),
        GradeOp::Posterize(v) => PlannedOp::Posterize(*v),
        GradeOp::GradientMap(v) => {
            if grey
                && let Some(i) = v
                    .stops
                    .iter()
                    .position(|s| !(s.colour.r == s.colour.g && s.colour.g == s.colour.b))
            {
                return Err(grey_refusal(
                    &format!("{field}.stops[{i}].colour"),
                    "a coloured gradient stop",
                ));
            }
            PlannedOp::GradientMap(v.clone())
        }
        GradeOp::SelectiveColour(v) => {
            if grey {
                return Err(grey_refusal(field, "selective colour"));
            }
            PlannedOp::SelectiveColour(v.clone())
        }
        GradeOp::GaussianBlur(v) => PlannedOp::GaussianBlur(*v),
        GradeOp::MotionBlur(v) => PlannedOp::MotionBlur(*v),
        GradeOp::HighPass(v) => PlannedOp::HighPass(*v),
        GradeOp::ColourGrade(v) => {
            if grey
                && [v.shadows, v.midtones, v.highlights, v.global]
                    .iter()
                    .any(|w| w.saturation != 0.0)
            {
                return Err(grey_refusal(field, "a colour-grading tint"));
            }
            PlannedOp::ColourGrade(*v)
        }
        GradeOp::LogWheels(w) => {
            if grey {
                for (name, v) in [
                    ("shadow", w.shadow),
                    ("midtone", w.midtone),
                    ("highlight", w.highlight),
                    ("offset", w.offset),
                ] {
                    grey_triple(&format!("{field}.{name}"), v)?;
                }
            }
            PlannedOp::LogWheels(*w)
        }
        GradeOp::ChannelMixer(m) => {
            if grey {
                return Err(grey_refusal(field, "a channel mixer"));
            }
            PlannedOp::ChannelMixer(m.rows())
        }
        GradeOp::Defringe(d) => {
            if grey {
                return Err(grey_refusal(field, "defringing"));
            }
            PlannedOp::Defringe(*d, d.edges.sigma_px(width.min(height)))
        }
        GradeOp::AddColour(a) => PlannedOp::AddColour {
            colour: colour_for_stage(a.colour, &a.space, space, grey, hdr, field)?,
            amount: a.amount,
            stated: format!("{} in {}", rgb_str(a.colour), a.space.name()),
        },
        GradeOp::Fill(f) => PlannedOp::Fill {
            colour: colour_for_stage(f.colour, &f.space, space, grey, hdr, field)?,
            stated: format!("{} in {}", rgb_str(f.colour), f.space.name()),
        },
    })
}

fn plan_curves(c: &Curves) -> PlannedCurves {
    // A saturation multiplier of 1 everywhere, or a hue offset of 0
    // everywhere, is the identity: dropped here, so it costs no HSV round
    // trip and touches no sample. Flat control points give a spline that is
    // exactly that constant, so nothing else changes.
    let flat_at = |curve: &Curve, y: f32| curve.points.iter().all(|p| p.y == y);
    let identity = |curve: &Option<Curve>, y: f32| curve.as_ref().is_some_and(|c| flat_at(c, y));
    let dropped = [
        identity(&c.luma_vs_saturation, 1.0),
        identity(&c.hue_vs_saturation, 1.0),
        identity(&c.hue_vs_hue, 0.0),
        identity(&c.hue_vs_luma, 0.0),
        identity(&c.saturation_vs_saturation, 1.0),
    ];
    let build = |curve: &Option<Curve>| curve.as_ref().map(Spline::new);
    let keep = |curve: &Option<Curve>, drop: bool| if drop { None } else { build(curve) };
    let mut parts = Vec::new();
    for (name, curve, drop) in [
        ("master", &c.master, false),
        ("red", &c.red, false),
        ("green", &c.green, false),
        ("blue", &c.blue, false),
        ("luma→sat", &c.luma_vs_saturation, dropped[0]),
        ("hue→sat", &c.hue_vs_saturation, dropped[1]),
        ("hue→hue", &c.hue_vs_hue, dropped[2]),
        ("hue→luma", &c.hue_vs_luma, dropped[3]),
        ("sat→sat", &c.saturation_vs_saturation, dropped[4]),
    ] {
        if let Some(curve) = curve {
            let note = if drop { " (identity, skipped)" } else { "" };
            parts.push(format!("{name} {} pts{note}", curve.points.len()));
        }
    }
    PlannedCurves {
        master: build(&c.master),
        red: build(&c.red),
        green: build(&c.green),
        blue: build(&c.blue),
        luma_vs_saturation: keep(&c.luma_vs_saturation, dropped[0]),
        hue_vs_saturation: keep(&c.hue_vs_saturation, dropped[1]),
        hue_vs_hue: keep(&c.hue_vs_hue, dropped[2]),
        hue_vs_luma: keep(&c.hue_vs_luma, dropped[3]),
        saturation_vs_saturation: keep(&c.saturation_vs_saturation, dropped[4]),
        refine: c.refine_saturation.filter(|&r| r != 1.0),
        summary: match c.refine_saturation {
            Some(r) => format!("{}; refine saturation {r:.2}", parts.join(", ")),
            None => parts.join(", "),
        },
    }
}

// ── Run ──────────────────────────────────────────────────────────────────────

/// Per-run bookkeeping shared by every operation.
pub struct Ctx {
    pub luma: [f32; 3],
    pub clamped: u64,
}

impl Ctx {
    #[inline]
    fn luma(&self, px: &[f32]) -> f32 {
        if px.len() == 1 {
            px[0]
        } else {
            self.luma[0] * px[0] + self.luma[1] * px[1] + self.luma[2] * px[2]
        }
    }
}

/// Run a planned grade over interleaved `f32` samples (`channels` = 1 or 3) in
/// the linear working space, in place. The buffer is `window`'s size; the plan
/// was made for `window`'s frame.
///
/// With `probe` set the grade hands back the plane it names (the buffer's
/// size): in place of the picture, when it runs only as far as the plane
/// and the buffer is then partly graded and not for output; or beside it
/// (`Probe::beside`), when it runs to the end and the buffer is the picture
/// a run with no probe makes, byte for byte.
///
/// `cancel` is looked at before every layer and every operation, and between
/// the chunks of a run of pointwise operations; a cancelled
/// grade stops there with `Cancelled { stage: "grade" }` and the buffer is
/// not for output either.
#[cfg(test)]
pub fn run(
    buf: &mut Vec<f32>,
    channels: u8,
    window: &Window,
    plan: &GradePlan,
    threads: usize,
    probe: Option<Probe>,
    cancel: Cancel,
) -> Result<(GradeReport, Option<Vec<f32>>), PixlError> {
    run_checked(
        buf,
        channels,
        window,
        plan,
        threads,
        probe,
        cancel,
        &crate::sanity::OFF,
        &mut HeldRun::off(),
        "grade",
    )
}

/// The light held for the Dehaze at `path`, measured with the patch this
/// run uses; refused by `held` otherwise.
pub(crate) fn held_dehaze(
    h: &crate::held::HeldMeasurements,
    path: &str,
    frame: (u32, u32),
    radius_px: usize,
    d: &Dehaze,
) -> Result<[f32; 3], PixlError> {
    match h.take(path, "Dehaze", frame)? {
        crate::held::Held::Dehaze {
            radius_px: r,
            light,
        } if *r == radius_px => Ok(*light),
        crate::held::Held::Dehaze { radius_px: r, .. } => Err(crate::held::refused(
            path,
            format!(
                "was measured with a patch of {r} px, and the op's radius {:.4} is {radius_px} px on this frame; render without held to measure again",
                d.radius
            ),
        )),
        other => Err(crate::held::refused(
            path,
            format!("holds a {}'s measurement", other.kind()),
        )),
    }
}

/// The noise held for the Denoise at `path`, over this run's levels and
/// for every plane it denoises; refused by `held` otherwise.
pub(crate) fn held_denoise<'h>(
    h: &'h crate::held::HeldMeasurements,
    path: &str,
    frame: (u32, u32),
    levels: usize,
    d: &Denoise,
    ch: usize,
) -> Result<&'h denoise::Curves, PixlError> {
    let crate::held::Held::Denoise { levels: l, curves } = h.take(path, "Denoise", frame)? else {
        return Err(crate::held::refused(path, "holds another op's measurement"));
    };
    if *l != levels {
        return Err(crate::held::refused(
            path,
            format!(
                "was measured over {l} wavelet levels, and the op's reach {:.4} takes {levels} on this frame; render without held to measure again",
                d.reach
            ),
        ));
    }
    let luma = d.luminance > 0.0;
    let chroma = d.colour > 0.0 && ch == 3;
    if (luma && curves[0].is_none()) || (chroma && (curves[1].is_none() || curves[2].is_none())) {
        return Err(crate::held::refused(
            path,
            "was measured for fewer planes than the op now denoises (luminance, colour); render without held to measure again",
        ));
    }
    Ok(curves.as_ref())
}

/// What a grade's run does with measurements (Pass 116e): the ops that
/// measure apply `given`'s, when there is one, and otherwise measure and,
/// when the run covers the whole frame, record what they measured in
/// `made`.
pub(crate) struct HeldRun<'a> {
    pub given: Option<&'a crate::held::HeldMeasurements>,
    pub made: Vec<crate::held::HeldEntry>,
    /// E62: a whole-frame run with nothing `given` also keeps each
    /// whole-frame refine's plane.
    pub hold_refines: bool,
}

impl HeldRun<'_> {
    /// Measure as always, keep nothing.
    #[cfg(test)]
    pub(crate) fn off() -> HeldRun<'static> {
        HeldRun {
            given: None,
            made: Vec::new(),
            hold_refines: false,
        }
    }
}

/// Whether `window` is its whole frame: only then is what an op measured
/// the picture's, and kept.
fn whole(window: &Window) -> bool {
    window.x == 0
        && window.y == 0
        && (window.width, window.height) == (window.frame_width, window.frame_height)
}

/// [`run`], with the conversion's checks (Pass 98): after each op, each
/// named by its field under `field` (`grade`, or `sdr.grade`), and after
/// each layer's composite.
#[expect(clippy::too_many_arguments)]
pub(crate) fn run_checked(
    buf: &mut Vec<f32>,
    channels: u8,
    window: &Window,
    plan: &GradePlan,
    threads: usize,
    probe: Option<Probe>,
    cancel: Cancel,
    checks: &crate::sanity::Checks,
    held: &mut HeldRun<'_>,
    field: &str,
) -> Result<(GradeReport, Option<Vec<f32>>), PixlError> {
    let started = Instant::now();
    let (width, height) = (window.width, window.height);
    let ch = channels as usize;
    let pixels = width as usize * height as usize;
    if buf.len() != pixels * ch {
        return Err(PixlError::grade(
            "geometry",
            format!(
                "a {width}x{height}x{channels} image needs {} samples, the buffer holds {}",
                pixels * ch,
                buf.len()
            ),
        ));
    }
    let mut report = GradeReport {
        layers: Vec::with_capacity(plan.layers.len()),
        clamped_samples: crate::color::grade::ClampedSamples::Counted(0),
        qualifier_coverage: Vec::new(),
        guarded_pixels: plan.guard.as_ref().map(|_| 0),
        grade_ms: 0,
    };
    let mut clamped: u64 = 0;
    // The guard's record of which pixels are colours, made before the first
    // step that runs, kept as each step moves them.
    let guard = plan.guard.as_ref().filter(|_| ch == 3);
    let mut colours: Option<Vec<u64>> = None;
    let guard_step = |buf: &mut [f32], report: &mut GradeReport, colours: &mut Option<Vec<u64>>| {
        if let (Some(g), Some(before)) = (guard, colours.as_deref()) {
            let (now, pulled) = g.after(buf, before, threads);
            *colours = Some(now);
            if let Some(n) = report.guarded_pixels.as_mut() {
                *n += pulled;
            }
        }
    };

    // One scratch buffer for the whole grade, reused by every layer that needs
    // its input kept: N layers cost one extra image, not N.
    let mut scratch: Vec<f32> = Vec::new();
    // The plane a probe beside the picture found.
    let mut found: Option<Vec<f32>> = None;

    for (li, layer) in plan.layers.iter().enumerate() {
        cancel.check("grade")?;
        let layer_started = Instant::now();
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
        // The probe, when it names a plane of this layer: its mask's, or
        // one found by running the layer's stages (a group's, a key's).
        let here = probe.filter(|p| p.mask.layer() as usize == li);
        let inspecting_layer =
            matches!(here, Some(p) if matches!(p.mask, MaskProbe::LayerMask { .. }));
        let inner = here.and_then(|p| ProbeRun::target(p.mask).map(|t| (t, p.beside)));
        let off = !layer.runs();

        // A disabled layer, or one at zero opacity, leaves the pixels exactly
        // where it found them. Its stages do not run — the result would be
        // discarded — but it was planned, so its files were still read and its
        // refusals still raised. An inspection still shows what its mask
        // selects: that is the point of looking.
        if off && here.is_none() {
            line.layer_ms = layer_started.elapsed().as_millis() as u64;
            report.layers.push(line);
            continue;
        }

        // The mask reads the layer's *input*: what the caller saw when they
        // drew it, not what this layer is about to make of it.
        let mut empty = false;
        let mask = match &layer.mask {
            None => None,
            Some(plan) => {
                let mut ctx = Ctx {
                    luma: BT709,
                    clamped: 0,
                };
                let mask_field = format!("{field}.layers[{li}].mask");
                // An off layer's mask is evaluated for the probe alone: it
                // holds nothing and counts no clamp.
                let evaluated = mask_run::evaluate_held(
                    plan,
                    buf,
                    channels,
                    window,
                    threads,
                    &mut ctx,
                    (!off).then(|| mask_run::MaskHold {
                        field: &mask_field,
                        run: &mut *held,
                    }),
                )?;
                if !off {
                    clamped += ctx.clamped;
                }
                if inspecting_layer {
                    if here.is_some_and(|p| !p.beside) {
                        line.mask = Some(evaluated.report);
                        report.layers.push(line);
                        report.grade_ms = started.elapsed().as_millis() as u64;
                        report.clamped_samples =
                            crate::color::grade::ClampedSamples::Counted(clamped);
                        return Ok((report, Some(evaluated.plane)));
                    }
                    found = Some(evaluated.plane.clone());
                }
                empty = evaluated.support.is_none();
                line.mask = Some(evaluated.report);
                Some((evaluated.plane, evaluated.support))
            }
        };

        // A layer that changes nothing — off, or masked to nothing — is not
        // run, unless a plane the probe names lies in its stages: then they
        // run on a copy, for the plane alone, and the picture is untouched.
        if off || empty {
            if let Some((target, beside)) = inner {
                let mut copy = buf.clone();
                // The copy is thrown away, so its run stops at the plane.
                let mut run = ProbeRun::new(Some(target), false);
                let mut throwaway_clamped: u64 = 0;
                let mut throwaway = GradeReport {
                    layers: Vec::new(),
                    clamped_samples: crate::color::grade::ClampedSamples::Counted(0),
                    qualifier_coverage: Vec::new(),
                    guarded_pixels: None,
                    grade_ms: 0,
                };
                for (si, stage) in layer.stages.iter().enumerate() {
                    run_stage(
                        &mut copy,
                        channels,
                        window,
                        stage,
                        threads,
                        &mut throwaway_clamped,
                        &mut throwaway.qualifier_coverage,
                        &mut Vec::new(),
                        &mut run,
                        cancel,
                        &crate::sanity::OFF,
                        &mut HeldRun {
                            given: held.given,
                            made: Vec::new(),
                            hold_refines: false,
                        },
                        &format!("{field}.layers[{li}].stages[{si}]"),
                    )?;
                    if run.plane.is_some() {
                        break;
                    }
                }
                let plane = run.plane.take().ok_or_else(|| run.missing(li))?;
                if !beside {
                    report.layers.push(line);
                    report.grade_ms = started.elapsed().as_millis() as u64;
                    report.clamped_samples = crate::color::grade::ClampedSamples::Counted(clamped);
                    return Ok((report, Some(plane)));
                }
                found = Some(plane);
            }
            line.layer_ms = layer_started.elapsed().as_millis() as u64;
            report.layers.push(line);
            continue;
        }

        // E37: a masked layer runs over its mask's support grown by its
        // stages' summed reach (`LayerPlan::work_rect`), the rule a masked
        // group crops by. Outside the support the weight is exactly 0, so
        // the composite leaves those samples bit-identical to the input
        // whether the stages saw them or not; inside it every op has its
        // whole window, and the spatial ops sum exactly, so each pixel gets
        // the full run's value. A layer holding a plane the probe wants (a
        // group's, a key's) keeps the whole frame: the plane is the
        // buffer's size.
        let rect = match &mask {
            Some((_, support)) if inner.is_none() => layer.work_rect(
                *support,
                (width, height),
                &format!("{field}.layers[{li}]"),
                held.given,
            ),
            _ => None,
        };
        if let (Some(rect), Some((plane, _))) = (rect, &mask) {
            // The frame's record is made once per grade (by the first guarded
            // layer that finds none); a cropped layer then reads and writes
            // only its rectangle's bits.
            if let (Some(g), None) = (guard, &colours) {
                colours = Some(g.colours(buf, threads));
            }
            let input = crop(buf, ch, width, rect);
            let mut sub = input.clone();
            let sub_window = window.sub(rect);
            // The guard's record of the rectangle's pixels: the layer's
            // input's, kept for the step after the composite, and a copy
            // kept as the stages move them, exactly as the whole frame's
            // would be.
            let input_colours = colours.as_deref().map(|c| crop_bits(c, width, rect));
            let mut sub_colours = input_colours.clone();
            let mut probe = ProbeRun::new(None, false);
            for (si, stage) in layer.stages.iter().enumerate() {
                let stage_report = run_stage(
                    &mut sub,
                    channels,
                    &sub_window,
                    stage,
                    threads,
                    &mut clamped,
                    &mut report.qualifier_coverage,
                    &mut line.masks,
                    &mut probe,
                    cancel,
                    checks,
                    held,
                    &format!("{field}.layers[{li}].stages[{si}]"),
                )?;
                line.stages.push(stage_report);
                guard_step(&mut sub, &mut report, &mut sub_colours);
            }
            let weights = crop(plane, 1, width, rect);
            clamped += composite(
                &mut sub,
                &input,
                channels,
                &layer.blend,
                layer.opacity,
                Some(&weights),
                threads,
                (window.frame_width, rect.width, rect.x, rect.y),
            )?;
            // The step after the composite runs over the rectangle only.
            // Outside it every sample is the layer's input and every bit is
            // the input's record, and a marked pixel there is a colour (the
            // record marks a colour, or a pixel a pull put on the range's
            // edge, which is one within `GUARD_TOLERANCE_XY`), so the whole
            // frame's step would pull nothing there and keep every bit.
            let mut before = input_colours;
            guard_step(&mut sub, &mut report, &mut before);
            paste(buf, &sub, ch, width, rect);
            if let (Some(frame), Some(now)) = (colours.as_mut(), before.as_deref()) {
                paste_bits(frame, now, width, rect);
            }
            checks.pixels(
                "grade",
                Some(&format!("{field}.layers[{li}]")),
                buf,
                ch,
                None,
                (width, height),
                &crate::par::Threads::Scoped(threads as u32),
            )?;
            if let Some(m) = line.mask.as_mut() {
                m.ran_over = MaskBounds {
                    x: window.x + rect.x,
                    y: window.y + rect.y,
                    ..rect
                };
            }
            line.applied = true;
            line.layer_ms = layer_started.elapsed().as_millis() as u64;
            report.layers.push(line);
            continue;
        }
        let mask = mask.map(|(plane, _)| plane);

        if layer.needs_input() {
            scratch.clear();
            scratch.extend_from_slice(buf);
        }
        if let (Some(g), None) = (guard, &colours) {
            colours = Some(g.colours(buf, threads));
        }
        // The layer's input's colours: a composite pushes out of what the
        // layer was given.
        let input_colours = colours.clone().filter(|_| layer.needs_input());

        let mut run = ProbeRun::new(inner.map(|(t, _)| t), inner.is_some_and(|(_, b)| b));
        for (si, stage) in layer.stages.iter().enumerate() {
            let stage_report = run_stage(
                buf,
                channels,
                window,
                stage,
                threads,
                &mut clamped,
                &mut report.qualifier_coverage,
                &mut line.masks,
                &mut run,
                cancel,
                checks,
                held,
                &format!("{field}.layers[{li}].stages[{si}]"),
            )?;
            line.stages.push(stage_report);
            guard_step(buf, &mut report, &mut colours);
            if !run.beside
                && let Some(plane) = run.plane.take()
            {
                report.layers.push(line);
                report.grade_ms = started.elapsed().as_millis() as u64;
                report.clamped_samples = crate::color::grade::ClampedSamples::Counted(clamped);
                return Ok((report, Some(plane)));
            }
        }
        if run.target.is_some() {
            found = Some(run.plane.take().ok_or_else(|| run.missing(li))?);
        }

        if layer.needs_input() {
            clamped += composite(
                buf,
                &scratch,
                channels,
                &layer.blend,
                layer.opacity,
                mask.as_deref(),
                threads,
                (window.frame_width, window.width, window.x, window.y),
            )?;
            let mut before = input_colours;
            guard_step(buf, &mut report, &mut before);
            colours = before;
            checks.pixels(
                "grade",
                Some(&format!("{field}.layers[{li}]")),
                buf,
                ch,
                None,
                (width, height),
                &crate::par::Threads::Scoped(threads as u32),
            )?;
        }

        line.applied = true;
        line.layer_ms = layer_started.elapsed().as_millis() as u64;
        report.layers.push(line);
    }

    report.clamped_samples = crate::color::grade::ClampedSamples::Counted(clamped);
    report.grade_ms = started.elapsed().as_millis() as u64;
    Ok((report, found))
}

/// What an inspection asks a grade's run for: one plane, and whether the
/// run goes on to the picture (`beside`) or stops at the plane, which then
/// stands in place of the picture.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Probe {
    pub mask: MaskProbe,
    pub beside: bool,
}

/// A plane found by running a layer's operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Target {
    /// The n-th `Masked` group's coverage.
    Group(u32),
    /// The n-th `Qualifier`'s key, a group's own counted in their place.
    Qualifier(u32),
}

/// A run's probe through one layer's operations: what it wants, how many
/// groups and qualifiers have been passed, and the plane once it is found.
struct ProbeRun {
    target: Option<Target>,
    beside: bool,
    groups: u32,
    qualifiers: u32,
    plane: Option<Vec<f32>>,
}

impl ProbeRun {
    fn new(target: Option<Target>, beside: bool) -> Self {
        ProbeRun {
            target,
            beside,
            groups: 0,
            qualifiers: 0,
            plane: None,
        }
    }

    /// The target a mask probe names inside a layer's operations; `None`
    /// for the layer's own mask.
    fn target(mask: MaskProbe) -> Option<Target> {
        match mask {
            MaskProbe::LayerMask { .. } => None,
            MaskProbe::GroupMask { group, .. } => Some(Target::Group(group)),
            MaskProbe::QualifierKey { qualifier, .. } => Some(Target::Qualifier(qualifier)),
        }
    }

    /// Whether the run should stop: the plane stands in for the picture
    /// and has been found.
    fn done(&self) -> bool {
        !self.beside && self.plane.is_some()
    }

    /// Whether the qualifier the probe wants lies inside a group whose
    /// operations hold `inside` qualifiers (counted as [`qualifiers_in`]
    /// counts them): only that group then runs over the whole buffer (never
    /// its crop), so the key is the buffer's size, and runs on a copy if it
    /// would not run. Every other group runs as it would without the probe.
    fn qualifier_inside(&self, inside: u32) -> bool {
        matches!(self.target, Some(Target::Qualifier(n))
            if self.qualifiers <= n && n - self.qualifiers < inside)
    }

    /// The refusal when the layer ran out before the target (the request's
    /// counts are checked before a pixel moves; this is the backstop).
    fn missing(&self, li: usize) -> PixlError {
        match self.target {
            Some(Target::Group(g)) => PixlError::invalid(
                "inspect.group",
                format!(
                    "grade.layers[{li}] has {} masked group(s), so there is no group {g}",
                    self.groups
                ),
            ),
            Some(Target::Qualifier(q)) => PixlError::invalid(
                "inspect.qualifier",
                format!(
                    "grade.layers[{li}] has {} qualifier(s), so there is no qualifier {q}",
                    self.qualifiers
                ),
            ),
            None => PixlError::invalid("inspect", "the probe names no plane in this layer"),
        }
    }
}

/// Combine a layer's result with the input it was given, by the formula on
/// [`GradeLayer`]. Returns how many samples a display-range blend had to
/// clamp into `0..=1` (see [`BlendMode`]); an integer sum per run, so the
/// same whatever the thread count.
#[expect(clippy::too_many_arguments)]
pub(crate) fn composite(
    result: &mut [f32],
    input: &[f32],
    channels: u8,
    blend: &BlendPlan,
    opacity: f32,
    mask: Option<&[f32]>,
    threads: usize,
    // (frame width, buffer width, origin x, origin y) in pixels: where this
    // buffer sits in the frame `Dissolve`'s index hashes, so a region gets
    // the full render's pixels (item 19).
    geom: (u32, u32, u32, u32),
) -> Result<u64, PixlError> {
    let ch = channels as usize;
    let mut clamped = 0u64;

    // A blend mode other than `Normal` reads both sides, so both have to be in
    // the space the formula is defined in.
    if blend.mode != BlendMode::Normal {
        let mut a = copy_on(input, &par::Threads::Scoped(threads as u32));
        to_blend_space(&mut a, channels, blend, threads)?;
        to_blend_space(result, channels, blend, threads)?;
        let mode = blend.mode;
        let a = &a;
        if blend.clamp_inputs {
            // Only a pixel the layer reaches counts: one at weight 0 is
            // copied back from the input untouched below.
            clamped = par::map_runs(result, ch, threads, |first, run| {
                let a = &a[first * ch..first * ch + run.len()];
                let mut clamped = 0u64;
                for (i, px) in run.chunks_exact_mut(ch).enumerate() {
                    let reached = opacity * mask.map_or(1.0, |m| m[first + i]) > 0.0;
                    if mode.is_nonseparable() {
                        // plan_blend refused this mode on one channel.
                        let ain = [a[i * ch], a[i * ch + 1], a[i * ch + 2]];
                        let bin = [px[0], px[1], px[2]];
                        let (x, y) = (
                            ain.map(|v| v.clamp(0.0, 1.0)),
                            bin.map(|v| v.clamp(0.0, 1.0)),
                        );
                        if reached {
                            clamped += (0..3)
                                .map(|c| u64::from(x[c] != ain[c]) + u64::from(y[c] != bin[c]))
                                .sum::<u64>();
                        }
                        px.copy_from_slice(&mode.apply_rgb(x, y));
                    } else {
                        for (r, &a0) in px.iter_mut().zip(&a[i * ch..(i + 1) * ch]) {
                            let (x, y) = (a0.clamp(0.0, 1.0), r.clamp(0.0, 1.0));
                            if reached {
                                clamped += u64::from(x != a0) + u64::from(y != *r);
                            }
                            *r = mode.apply(x, y);
                        }
                    }
                }
                clamped
            })
            .into_iter()
            .sum();
        } else {
            par::for_each_run(result, ch, threads, |first, run| {
                let a = &a[first * ch..first * ch + run.len()];
                for (i, px) in run.chunks_exact_mut(ch).enumerate() {
                    if mode.is_nonseparable() {
                        let ain = [a[i * ch], a[i * ch + 1], a[i * ch + 2]];
                        px.copy_from_slice(&mode.apply_rgb(ain, [px[0], px[1], px[2]]));
                    } else {
                        for (r, &ain) in px.iter_mut().zip(&a[i * ch..(i + 1) * ch]) {
                            *r = mode.apply(ain, *r);
                        }
                    }
                }
            });
        }
        from_blend_space(result, channels, blend, threads)?;
    }

    par::for_each_run(result, ch, threads, |first, run| {
        let inputs = &input[first * ch..first * ch + run.len()];
        for (i, (px, inp)) in run
            .chunks_exact_mut(ch)
            .zip(inputs.chunks_exact(ch))
            .enumerate()
        {
            let w0 = opacity * mask.map_or(1.0, |m| m[first + i]);
            // Dissolve: the blend pass above already put the source in
            // `result`; the weight becomes the pixel's own selection.
            let w = if blend.mode == BlendMode::Dissolve {
                dissolved(w0, first + i, geom)
            } else {
                w0
            };
            if w <= 0.0 {
                // Untouched: the sample is bit-identical to what came in.
                px.copy_from_slice(inp);
            } else if w < 1.0 {
                for (c, &i0) in px.iter_mut().zip(inp.iter()) {
                    *c = lerp_kept(i0, *c, w);
                }
            }
            // w >= 1.0 keeps the layer's own value exactly, with no lerp to
            // round it.
        }
    });
    Ok(clamped)
}

/// Dissolve's choice for pixel `k` of a buffer, of weight `w`: 1 or 0 by
/// [`crate::color::grade::dissolve_fraction`] of its place in the frame (a
/// weight of 0 or 1 is itself). `geom` is [`composite`]'s.
pub(crate) fn dissolved(w: f32, k: usize, (frame_w, buf_w, ox, oy): (u32, u32, u32, u32)) -> f32 {
    if w <= 0.0 || w >= 1.0 {
        return w;
    }
    let (k, buf_w) = (k as u64, u64::from(buf_w.max(1)));
    let global = (u64::from(oy) + k / buf_w) * u64::from(frame_w) + u64::from(ox) + k % buf_w;
    if crate::color::grade::dissolve_fraction(global) < w {
        1.0
    } else {
        0.0
    }
}

/// `B = blend.mode(backdrop, source)` per channel, computed in the blend's
/// space and returned in the working space — what an overlay composites
/// with. A display-range mode in an SDR encoded space clamps its inputs into
/// `0..=1` as a layer's does. `Normal` is the source itself, borrowed.
pub(crate) fn blended<'a>(
    blend: &BlendPlan,
    backdrop: &[f32],
    source: &'a [f32],
    channels: u8,
    threads: usize,
) -> Result<Cow<'a, [f32]>, PixlError> {
    if blend.mode == BlendMode::Normal {
        return Ok(Cow::Borrowed(source));
    }
    let ch = channels as usize;
    let mut a = backdrop.to_vec();
    let mut b = source.to_vec();
    to_blend_space(&mut a, channels, blend, threads)?;
    to_blend_space(&mut b, channels, blend, threads)?;
    let (mode, clamp, a) = (blend.mode, blend.clamp_inputs, &a);
    par::for_each_run(&mut b, ch, threads, |first, run| {
        for (i, px) in run.chunks_exact_mut(ch).enumerate() {
            let k = first + i;
            if mode.is_nonseparable() {
                // plan_blend refused this mode on one channel.
                let ain = [a[k * ch], a[k * ch + 1], a[k * ch + 2]];
                let bin = [px[0], px[1], px[2]];
                let (x, y) = if clamp {
                    (
                        ain.map(|v| v.clamp(0.0, 1.0)),
                        bin.map(|v| v.clamp(0.0, 1.0)),
                    )
                } else {
                    (ain, bin)
                };
                px.copy_from_slice(&mode.apply_rgb(x, y));
            } else {
                for (c, &a0) in px.iter_mut().zip(&a[k * ch..(k + 1) * ch]) {
                    let (x, y) = if clamp {
                        (a0.clamp(0.0, 1.0), c.clamp(0.0, 1.0))
                    } else {
                        (a0, *c)
                    };
                    *c = mode.apply(x, y);
                }
            }
        }
    });
    from_blend_space(&mut b, channels, blend, threads)?;
    Ok(Cow::Owned(b))
}

fn to_blend_space(
    buf: &mut [f32],
    channels: u8,
    blend: &BlendPlan,
    threads: usize,
) -> Result<(), PixlError> {
    if let Some(moves) = &blend.moves {
        moves.enter.apply(buf, threads)?;
    } else if let Some((transfer, scale)) = blend.hdr {
        into_hdr_signal(buf, channels, transfer, scale, threads)?;
    } else if let Some(d) = blend.domain {
        let ch = channels as usize;
        par::for_each_run(buf, ch, threads, |_, run| {
            for px in run.chunks_exact_mut(ch) {
                if let Some(m) = &d.into {
                    let v = [px[0], px[1], px[2]];
                    for (r, o) in px.iter_mut().enumerate() {
                        *o = m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2];
                    }
                }
                for v in px.iter_mut() {
                    *v = d.tones.of(*v);
                }
            }
        });
    }
    Ok(())
}

fn from_blend_space(
    buf: &mut [f32],
    channels: u8,
    blend: &BlendPlan,
    threads: usize,
) -> Result<(), PixlError> {
    if let Some(moves) = &blend.moves {
        moves.leave.apply(buf, threads)?;
    } else if let Some((transfer, scale)) = blend.hdr {
        out_of_hdr_signal(buf, channels, transfer, scale, threads)?;
    } else if let Some(d) = blend.domain {
        let ch = channels as usize;
        par::for_each_run(buf, ch, threads, |_, run| {
            for px in run.chunks_exact_mut(ch) {
                for v in px.iter_mut() {
                    *v = d.tones.back(*v);
                }
                if let Some(m) = &d.out_of {
                    let v = [px[0], px[1], px[2]];
                    for (r, o) in px.iter_mut().enumerate() {
                        *o = m[r][0] * v[0] + m[r][1] * v[1] + m[r][2] * v[2];
                    }
                }
            }
        });
    }
    Ok(())
}

/// An effect's report line, saying so when it read its tones on the
/// stage's [`ToneScale`].
pub(crate) fn with_tones(line: String, stage: &StagePlan, read: bool) -> String {
    match stage.tones {
        Some(t) if read => format!("{line}; {}", t.describe()),
        _ => line,
    }
}

/// Every pixel's tone on the stage's [`ToneScale`]: the stage's values
/// back to the working space (a copy, a run at a time), then their
/// luminance on the scale. `None` when the stage has no tone scale (an SDR
/// pipeline), so the effect reads the stage's luminance clamped.
fn tone_plane(
    buf: &[f32],
    ch: usize,
    stage: &StagePlan,
    threads: usize,
) -> Result<Option<Vec<f32>>, PixlError> {
    let Some(tones) = stage.tones else {
        return Ok(None);
    };
    let luma = if ch == 1 {
        [1.0, 0.0, 0.0]
    } else {
        pixlrgb::luma()
    };
    let linear = stage.moves.is_none() && stage.hdr.is_none();
    let mut plane = vec![0f32; buf.len() / ch];
    par::map_runs(&mut plane, 1, threads, |first, run| {
        let src = &buf[first * ch..(first + run.len()) * ch];
        let mut copy;
        let lin = if linear {
            src
        } else {
            copy = src.to_vec();
            leave_stage(stage, &mut copy, ch as u8, 1)?;
            &copy[..]
        };
        for (o, px) in run.iter_mut().zip(lin.chunks_exact(ch)) {
            let y = if ch == 1 {
                px[0]
            } else {
                luma[0] * px[0] + luma[1] * px[1] + luma[2] * px[2]
            };
            *o = tones.tone(y);
        }
        Ok(())
    })
    .into_iter()
    .collect::<Result<(), PixlError>>()?;
    Ok(Some(plane))
}

/// Into a `Rec2100Pq` / `Rec2100Hlg` stage or blend: working → Rec.2020 (a
/// Rec.2100 signal's primaries) × white → nits → signal, clipped to the
/// signal's `0..=1` as any encoding is, so a colour outside Rec.2020 leaves
/// the stage on its edge.
fn into_hdr_signal(
    buf: &mut [f32],
    channels: u8,
    transfer: u8,
    scale: HdrScale,
    threads: usize,
) -> Result<(), PixlError> {
    let ch = channels as usize;
    let to_2020 = pixlrgb::to_rec2020();
    par::map_runs(buf, ch, threads, |_, run| {
        pixlrgb::apply(run, ch, &to_2020);
        for v in run.iter_mut() {
            *v = (*v * scale.white_nits).max(0.0);
        }
        hdr::nits_to_signal(run, channels, transfer, scale.peak_nits)?;
        for v in run.iter_mut() {
            *v = v.clamp(0.0, 1.0);
        }
        Ok(())
    })
    .into_iter()
    .collect()
}

/// The inverse of [`into_hdr_signal`]: signal → nits → Rec.2020 → working
/// values.
fn out_of_hdr_signal(
    buf: &mut [f32],
    channels: u8,
    transfer: u8,
    scale: HdrScale,
    threads: usize,
) -> Result<(), PixlError> {
    let ch = channels as usize;
    let from_2020 = pixlrgb::from_rec2020();
    par::map_runs(buf, ch, threads, |_, run| {
        for v in run.iter_mut() {
            *v = v.clamp(0.0, 1.0);
        }
        hdr::signal_to_nits(run, channels, transfer, scale.peak_nits)?;
        for v in run.iter_mut() {
            *v /= scale.white_nits;
        }
        pixlrgb::apply(run, ch, &from_2020);
        Ok(())
    })
    .into_iter()
    .collect()
}

/// Samples [`walk`] takes through its ops at a time: 256 KB of them, which
/// the second-level cache holds.
const CHUNK_SAMPLES: usize = 1 << 16;

/// A run of whole pixels through one pointwise op, and what it counted.
type Kernel<'a> = dyn Fn(&mut [f32]) -> Result<lut::Applied, PixlError> + Sync + 'a;

/// An op that reads only the pixel it writes, as [`walk`] takes it.
struct Pointwise<'a> {
    run: Box<Kernel<'a>>,
    /// The report line, from what `run` counted as `beyond` over every pixel.
    line: Box<dyn Fn(u64) -> String + Sync + 'a>,
}

/// A kernel of `f` on every `ch`-sample pixel of its run.
fn per_pixel<'a>(
    ch: usize,
    luma: [f32; 3],
    f: impl Fn(&mut [f32], &mut Ctx) + Sync + 'a,
) -> Box<Kernel<'a>> {
    Box::new(move |run: &mut [f32]| {
        let mut ctx = Ctx { luma, clamped: 0 };
        for px in run.chunks_exact_mut(ch) {
            f(px, &mut ctx);
        }
        Ok(lut::Applied {
            clamped: ctx.clamped,
            beyond: 0,
        })
    })
}

/// The kernel of an op at its identity: no sample is touched.
fn untouched<'a>() -> Box<Kernel<'a>> {
    Box::new(|_: &mut [f32]| Ok(lut::Applied::default()))
}

/// Every RGB pixel through the matrix `m`, output channel by output channel.
fn matrixed(m: &[[f32; 3]; 3], luma: [f32; 3]) -> Box<Kernel<'_>> {
    per_pixel(3, luma, move |px, _| {
        let (r, g, b) = (px[0], px[1], px[2]);
        px[0] = m[0][0] * r + m[0][1] * g + m[0][2] * b;
        px[1] = m[1][0] * r + m[1][1] * g + m[1][2] * b;
        px[2] = m[2][0] * r + m[2][1] * g + m[2][2] * b;
    })
}

/// An op in ICtCp, in linear light whatever the stage: each run leaves the
/// stage, moves, and comes back; a pixel `apply` leaves keeps its bits, and
/// one outside Rec.2020's LMS cone is counted as `beyond`.
fn in_linear<'a>(
    stage: &'a StagePlan,
    apply: impl Fn(&mut [f32; 3]) -> (bool, bool) + Sync + 'a,
) -> Box<Kernel<'a>> {
    Box::new(move |run: &mut [f32]| {
        let mut lin = run.to_vec();
        leave_stage(stage, &mut lin, 3, 1)?;
        let mut moved = vec![false; run.len() / 3];
        let mut outside = 0u64;
        for (m, px) in moved.iter_mut().zip(lin.as_chunks_mut::<3>().0) {
            let (did, out) = apply(px);
            *m = did;
            outside += u64::from(out);
        }
        enter_stage(stage, &mut lin, 3, 1)?;
        for ((out, new), m) in run
            .as_chunks_mut::<3>()
            .0
            .iter_mut()
            .zip(lin.as_chunks::<3>().0)
            .zip(moved)
        {
            if m {
                out.copy_from_slice(new);
            }
        }
        Ok(lut::Applied {
            clamped: 0,
            beyond: outside,
        })
    })
}

/// `run` under the op's own report line, [`pointwise_line`].
fn said<'a>(op: &'a PlannedOp, ch: usize, luma: [f32; 3], run: Box<Kernel<'a>>) -> Pointwise<'a> {
    Pointwise {
        run,
        line: Box::new(move |_| pointwise_line(op, ch, luma).unwrap_or_default()),
    }
}

/// An op at its identity whose line [`pointwise_line`] does not write.
fn idle<'a>(line: &'static str) -> Pointwise<'a> {
    Pointwise {
        run: untouched(),
        line: Box::new(move |_| line.to_string()),
    }
}

/// `op` as a kernel [`walk`] can run, where it reads only its own pixel;
/// `None` for one that reads further, measures what it sees, or keys a plane.
fn pointwise_op<'a>(
    op: &'a PlannedOp,
    ch: usize,
    luma: [f32; 3],
    stage: &'a StagePlan,
) -> Option<Pointwise<'a>> {
    let run = match op {
        PlannedOp::Lut {
            lut, amount, name, ..
        } if *amount == 0.0 => {
            return Some(Pointwise {
                run: untouched(),
                line: Box::new(move |_| {
                    format!(
                        "{} {name}, amount 0.00 (identity, nothing to do)",
                        lut::describe(lut)
                    )
                }),
            });
        }
        PlannedOp::Lut {
            lut,
            amount,
            out_of_domain,
            name,
        } => {
            let (amount, ood) = (*amount, *out_of_domain);
            return Some(Pointwise {
                run: Box::new(move |run: &mut [f32]| match lut.kind {
                    LutKind::Cube3d { .. } => lut::apply_3d(lut, run, amount, ood),
                    LutKind::Shaper1d { .. } => lut::apply_1d(lut, run, ch as u8, amount, ood),
                }),
                line: Box::new(move |beyond| lut_line(lut, name, amount, ood, beyond)),
            });
        }
        PlannedOp::Primary(p) if p.is_identity() => untouched(),
        PlannedOp::Primary(p) => {
            let m = 2f32.powf(p.exposure);
            per_pixel(ch, luma, move |px, c| apply_primary(px, p, m, c))
        }
        PlannedOp::Tone(t, _) if t.is_identity() => {
            return Some(idle("tone: every band at 0, nothing to do"));
        }
        PlannedOp::Tone(t, None) => per_pixel(ch, luma, move |px, c| apply_tone(px, t, c)),
        PlannedOp::WhiteBalance { wb, .. } if wb.is_identity() => untouched(),
        PlannedOp::WhiteBalance { matrix, .. } => matrixed(matrix, luma),
        PlannedOp::Vibrance(v) if v.is_identity() => untouched(),
        PlannedOp::Vibrance(v) => per_pixel(3, luma, move |px, c| apply_vibrance(px, v, c)),
        PlannedOp::LumaPrimary(l) if l.is_identity() => untouched(),
        PlannedOp::LumaPrimary(l) => per_pixel(ch, luma, move |px, c| apply_luma_primary(px, l, c)),
        PlannedOp::GainBalance { op: g, .. } if g.is_identity() => untouched(),
        PlannedOp::GainBalance { gains, .. } => per_pixel(3, luma, move |px, _| {
            for (v, g) in px.iter_mut().zip(gains) {
                *v *= *g;
            }
        }),
        PlannedOp::ParametricCurve(p) if p.op.is_identity() => untouched(),
        PlannedOp::ParametricCurve(p) => {
            let spline = &p.spline;
            per_pixel(ch, luma, move |px, _| {
                for v in px.iter_mut() {
                    // Pinned at 0 and 1, and the identity past them.
                    if (0.0..=1.0).contains(v) {
                        *v = spline.eval(*v);
                    }
                }
            })
        }
        PlannedOp::Curves(c) if c.is_identity() => untouched(),
        PlannedOp::Curves(c) => per_pixel(ch, luma, move |px, cx| apply_curves(px, c, cx)),
        PlannedOp::HslBands(h) if h.is_identity() => untouched(),
        PlannedOp::HslBands(h) => {
            let bands = h.bands();
            per_pixel(3, luma, move |px, _| {
                apply_hsl_bands(px, &bands, HSL_LUMINANCE_STOPS)
            })
        }
        PlannedOp::PerceptualHsl(_, h) if h.is_identity() => {
            return Some(idle("perceptual hsl: identity, nothing to do"));
        }
        PlannedOp::PerceptualHsl(p, h) => {
            return Some(Pointwise {
                run: in_linear(stage, move |px| p.apply(px)),
                line: Box::new(move |outside| perceptual_line(h, outside)),
            });
        }
        PlannedOp::Density(_, d) if d.is_identity() => {
            return Some(idle("density: identity, nothing to do"));
        }
        PlannedOp::Density(p, d) => {
            return Some(Pointwise {
                run: in_linear(stage, move |px| p.apply(px)),
                line: Box::new(move |outside| density_line(d, outside)),
            });
        }
        PlannedOp::Cdl(c) if c.is_identity() => untouched(),
        PlannedOp::Cdl(c) => per_pixel(ch, luma, move |px, cx| apply_cdl(px, c, cx)),
        PlannedOp::Levels(l) if l.is_identity() => untouched(),
        PlannedOp::Levels(l) => per_pixel(ch, luma, move |px, c| apply_levels(px, l, c)),
        PlannedOp::Threshold(t) => per_pixel(ch, luma, move |px, c| apply_threshold(px, t, c)),
        PlannedOp::Posterize(p) => per_pixel(ch, luma, move |px, c| apply_posterize(px, p, c)),
        PlannedOp::GradientMap(g) => per_pixel(ch, luma, move |px, c| apply_gradient_map(px, g, c)),
        PlannedOp::SelectiveColour(s) if s.is_identity() => untouched(),
        PlannedOp::SelectiveColour(s) => {
            per_pixel(ch, luma, move |px, c| apply_selective_color(px, s, c))
        }
        PlannedOp::AddColour { colour, amount, .. } => {
            let add = colour.map(|c| amount * c);
            if *amount == 0.0 || add[..ch].iter().all(|&a| a == 0.0) {
                untouched()
            } else {
                per_pixel(ch, luma, move |px, _| {
                    // A zero addend is skipped, not added: −0.0 + 0.0 is +0.0.
                    for (v, &a) in px.iter_mut().zip(&add) {
                        if a != 0.0 {
                            *v += a;
                        }
                    }
                })
            }
        }
        PlannedOp::Fill { colour, .. } => per_pixel(ch, luma, move |px, _| {
            px.copy_from_slice(&colour[..ch]);
        }),
        PlannedOp::LogWheels(w) => {
            return Some(Pointwise {
                run: Box::new(move |run: &mut [f32]| {
                    effects::log_wheels(run, ch, w, luma, 1).map(|_| lut::Applied::default())
                }),
                line: Box::new(move |_| effects::log_wheels_said(w)),
            });
        }
        PlannedOp::ChannelMixer(m) if *m == ChannelMixer::IDENTITY.rows() => untouched(),
        PlannedOp::ChannelMixer(m) => matrixed(m, luma),
        PlannedOp::Qualifier { .. }
        | PlannedOp::Tone(_, Some(_))
        | PlannedOp::Denoise(_)
        | PlannedOp::Sharpen(_)
        | PlannedOp::LocalContrast(..)
        | PlannedOp::Dehaze(_)
        | PlannedOp::Vignette(_)
        | PlannedOp::Grain(_)
        | PlannedOp::Halation { .. }
        | PlannedOp::Bloom { .. }
        | PlannedOp::GaussianBlur(_)
        | PlannedOp::MotionBlur(_)
        | PlannedOp::HighPass(_)
        | PlannedOp::ColourGrade(_)
        | PlannedOp::Defringe(..)
        | PlannedOp::Masked { .. }
        | PlannedOp::Smoothed { .. } => return None,
    };
    Some(said(op, ch, luma, run))
}

/// What stops a [`walk`] at an op.
enum Halt {
    /// The op refused its run.
    Failed(PixlError),
    /// The op left a sample that is not a number.
    BadSample,
}

/// What one thread's share of a [`walk`] saw, op by op.
struct Walked {
    counts: Vec<lut::Applied>,
    seen: Vec<Pieces>,
    stop: Option<(usize, Halt)>,
}

/// `ops`, the grade's from `ops[first]` on, as one walk: each thread takes a
/// chunk of its run of pixels through every op and that op's check before it
/// touches the next chunk. The refusal is the one the ops run one at a time
/// give, whichever chunk found it: the earliest op that made a bad sample,
/// with its first such sample and their count over the whole buffer. Cancel
/// is looked at between chunks. Returns what each op counted.
#[expect(clippy::too_many_arguments)]
fn walk(
    buf: &mut [f32],
    ch: usize,
    size: (u32, u32),
    threads: usize,
    ops: &[Pointwise],
    fields: Fields<'_>,
    first: usize,
    cancel: Cancel,
    checks: &crate::sanity::Checks,
) -> Result<Vec<lut::Applied>, PixlError> {
    let (samples, chunk_len) = (buf.len(), CHUNK_SAMPLES / ch * ch);
    // How many ops are still to be looked at: past a stop, only what could
    // come before it.
    let upto = |stop: &Option<(usize, Halt)>| match stop {
        None => ops.len(),
        Some((i, Halt::BadSample)) => i + 1,
        Some((i, Halt::Failed(_))) => *i,
    };
    let runs = par::map_runs(buf, ch, threads, |pixel, run| {
        let mut walked = Walked {
            counts: vec![lut::Applied::default(); ops.len()],
            seen: vec![Pieces::NONE; ops.len()],
            stop: None,
        };
        for (k, chunk) in run.chunks_mut(chunk_len).enumerate() {
            if cancel.requested() {
                break;
            }
            for (i, op) in ops[..upto(&walked.stop)].iter().enumerate() {
                match (op.run)(chunk) {
                    Ok(counted) => walked.counts[i] += counted,
                    Err(e) => {
                        walked.stop = Some((i, Halt::Failed(e)));
                        break;
                    }
                }
                if checks.piece(chunk, pixel * ch + k * chunk_len, &mut walked.seen[i]) {
                    walked.stop = Some((i, Halt::BadSample));
                    break;
                }
            }
        }
        walked
    });
    cancel.check("grade")?;
    let mut counts = vec![lut::Applied::default(); ops.len()];
    let mut seen = vec![Pieces::NONE; ops.len()];
    let mut stops = Vec::new();
    for walked in runs {
        for (all, one) in counts.iter_mut().zip(walked.counts) {
            *all += one;
        }
        for (all, one) in seen.iter_mut().zip(walked.seen) {
            all.join(one);
        }
        stops.extend(walked.stop);
    }
    // The earliest op wins; at one op, its refusal comes before its check.
    let stop = stops
        .into_iter()
        .min_by_key(|(i, halt)| (*i, matches!(halt, Halt::BadSample)));
    for (i, seen) in seen.into_iter().take(upto(&stop)).enumerate() {
        checks.walked(&fields.of(first + i), samples, ch, size, seen)?;
    }
    match stop {
        Some((_, Halt::Failed(e))) => Err(e),
        Some((_, Halt::BadSample)) | None => Ok(counts),
    }
}

/// One stage: into its space, run its operations, back out.
#[expect(clippy::too_many_arguments)]
fn run_stage(
    buf: &mut Vec<f32>,
    channels: u8,
    window: &Window,
    stage: &StagePlan,
    threads: usize,
    clamped: &mut u64,
    coverage: &mut Vec<f32>,
    masks: &mut Vec<MaskReport>,
    probe: &mut ProbeRun,
    cancel: Cancel,
    checks: &crate::sanity::Checks,
    held: &mut HeldRun<'_>,
    field: &str,
) -> Result<GradeStageReport, PixlError> {
    let mut ctx = Ctx {
        luma: stage.luma,
        clamped: 0,
    };
    // Into the stage's space, if it is not the working space itself. An
    // HDR stage is entered by the transfer function: working × white →
    // nits → signal, clipped to the signal's 0..=1 as any encoding is.
    enter_stage(stage, buf, channels, threads)?;

    let mut lines = Vec::with_capacity(stage.ops.len());
    run_ops(
        buf,
        channels,
        window,
        threads,
        stage,
        &stage.ops,
        &mut ctx,
        &mut lines,
        coverage,
        masks,
        probe,
        cancel,
        checks,
        held,
        Fields::List(field),
    )?;

    // Back out to the working space.
    leave_stage(stage, buf, channels, threads)?;

    *clamped += ctx.clamped;
    Ok(GradeStageReport {
        space: stage_name(stage),
        ops: lines,
    })
}

/// The report line of an op the GPU runs (Pass 116c): the CPU's own text
/// for it (held equal by `the_device_lines_are_the_cpus`); `None` for an op
/// the device has no kernel for.
pub(crate) fn pointwise_line(op: &PlannedOp, ch: usize, luma: [f32; 3]) -> Option<String> {
    Some(match op {
        PlannedOp::Primary(p) => format!("primary: {}", describe_primary(p)),
        PlannedOp::Tone(t, None) if t.is_identity() => {
            "tone: every band at 0, nothing to do".to_string()
        }
        PlannedOp::Tone(t, None) => format!(
            "tone: highlights {:+.2}, shadows {:+.2}, whites {:+.2}, blacks {:+.2}",
            t.highlights, t.shadows, t.whites, t.blacks
        ),
        PlannedOp::HslBands(h) if h.is_identity() => {
            "hsl bands: identity, nothing to do".to_string()
        }
        PlannedOp::HslBands(h) => format!("hsl bands: {}", describe_bands(&h.bands())),
        PlannedOp::WhiteBalance { wb, .. } if wb.is_identity() => {
            "white balance: 6504 K, tint +0.0000 (the reference white, nothing to do)".to_string()
        }
        PlannedOp::WhiteBalance { wb, .. } => format!(
            "white balance: {:.0} K, tint {:+.4} Δuv (Bradford → D65)",
            wb.temperature_kelvin, wb.tint
        ),
        PlannedOp::Vibrance(v) if v.is_identity() => "vibrance: +0.00, nothing to do".to_string(),
        PlannedOp::Vibrance(v) => format!(
            "vibrance: {:+.2}, skin protection {:.2}",
            v.amount, v.skin_protection
        ),
        PlannedOp::LumaPrimary(l) if l.is_identity() => format!(
            "luma primary: lift 0, gamma 1, gain 1 (mix {:.2}), nothing to do",
            l.mix
        ),
        PlannedOp::LumaPrimary(l) => format!(
            "luma primary: lift {:+.3}, gamma {:.3}, gain {:.3}, mix {:.2}",
            l.lift, l.gamma, l.gain, l.mix
        ),
        PlannedOp::GainBalance { op, .. } if op.is_identity() => {
            "gain balance: 6504 K, tint +0.0000 (the reference white, nothing to do)".to_string()
        }
        PlannedOp::GainBalance { op, gains } => format!(
            "gain balance: {:.0} K, tint {:+.4} Δuv → gains {}{}",
            op.temperature_kelvin,
            op.tint,
            rgb_str(Rgb {
                r: gains[0],
                g: gains[1],
                b: gains[2]
            }),
            if op.hold_luminance {
                ", luminance held"
            } else {
                ""
            }
        ),
        PlannedOp::ParametricCurve(p) if p.op.is_identity() => {
            "parametric curve: every slider at 0, nothing to do".to_string()
        }
        PlannedOp::ParametricCurve(p) => {
            let op = &p.op;
            format!(
                "parametric curve: shadows {:+.2}, darks {:+.2}, lights {:+.2}, highlights {:+.2}; splits {:.2}/{:.2}/{:.2}; reach {}",
                op.shadows,
                op.darks,
                op.lights,
                op.highlights,
                op.splits.low,
                op.splits.mid,
                op.splits.high,
                match op.reach {
                    CurveReach::HalfGap => "half gap".to_string(),
                    CurveReach::Range(r) => format!("{r:.3} of the range"),
                }
            )
        }
        PlannedOp::Curves(c) => format!("curves: {}", c.summary),
        PlannedOp::Cdl(c) if c.is_identity() => "cdl: identity, nothing to do".to_string(),
        PlannedOp::Cdl(c) => format!(
            "cdl: slope {}, offset {}, power {}, saturation {:.3}",
            rgb_str(c.slope),
            rgb_str(c.offset),
            rgb_str(c.power),
            c.saturation
        ),
        PlannedOp::Levels(l) if l.is_identity() => {
            "levels: black 0.000, white 1.000, gamma 1.000 (identity, nothing to do)".to_string()
        }
        PlannedOp::Levels(l) => format!(
            "levels: black {:.3}, white {:.3}, gamma {:.3} (out = t^(1/γ))",
            l.black, l.white, l.gamma
        ),
        PlannedOp::Threshold(t) => {
            format!("threshold: level {:.3} (luma ≥ level → 1, else 0)", t.level)
        }
        PlannedOp::Posterize(p) => format!("posterize: {} levels per channel", p.levels),
        PlannedOp::GradientMap(g) => format!(
            "gradient map: {} stops, {} at 0.00 to {} at 1.00",
            g.stops.len(),
            rgb_str(g.stops[0].colour),
            rgb_str(g.stops[g.stops.len() - 1].colour)
        ),
        PlannedOp::SelectiveColour(s) if s.is_identity() => {
            "selective colour: every delta 0, nothing to do".to_string()
        }
        PlannedOp::SelectiveColour(s) => {
            let parts: Vec<String> = s
                .adjustments
                .iter()
                .map(|a| {
                    format!(
                        "{} cyan {:+.2}, magenta {:+.2}, yellow {:+.2}, black {:+.2}",
                        a.colour.name(),
                        a.cyan,
                        a.magenta,
                        a.yellow,
                        a.black
                    )
                })
                .collect();
            format!(
                "selective colour: {} ({}): {}",
                if s.relative { "relative" } else { "absolute" },
                s.adjustments.len(),
                parts.join("; ")
            )
        }
        PlannedOp::AddColour {
            colour,
            amount,
            stated,
        } => {
            let add = colour.map(|c| amount * c);
            if *amount == 0.0 || add[..ch].iter().all(|&a| a == 0.0) {
                format!("add colour: {stated}, amount {amount}: nothing to add")
            } else {
                let y = if ch == 1 {
                    add[0]
                } else {
                    luma[0] * add[0] + luma[1] * add[1] + luma[2] * add[2]
                };
                format!(
                    "add colour: {stated} = ({:.6}, {:.6}, {:.6}) in the stage's space, amount {amount}; adds luminance {y:.6}",
                    colour[0], colour[1], colour[2]
                )
            }
        }
        PlannedOp::Fill { colour, stated } => format!(
            "fill: {stated} = ({:.6}, {:.6}, {:.6}) in the stage's space",
            colour[0], colour[1], colour[2]
        ),
        PlannedOp::ChannelMixer(m) => {
            let row = |r: [f32; 3]| {
                rgb_str(Rgb {
                    r: r[0],
                    g: r[1],
                    b: r[2],
                })
            };
            format!(
                "channel mixer: red {}, green {}, blue {}",
                row(m[0]),
                row(m[1]),
                row(m[2])
            )
        }
        PlannedOp::Lut { .. }
        | PlannedOp::Qualifier { .. }
        | PlannedOp::Tone(_, Some(_))
        | PlannedOp::PerceptualHsl(..)
        | PlannedOp::Denoise(_)
        | PlannedOp::Sharpen(_)
        | PlannedOp::LocalContrast(..)
        | PlannedOp::Dehaze(_)
        | PlannedOp::Vignette(_)
        | PlannedOp::Grain(_)
        | PlannedOp::Halation { .. }
        | PlannedOp::Bloom { .. }
        | PlannedOp::Density(..)
        | PlannedOp::GaussianBlur(_)
        | PlannedOp::MotionBlur(_)
        | PlannedOp::HighPass(_)
        | PlannedOp::ColourGrade(_)
        | PlannedOp::LogWheels(_)
        | PlannedOp::Defringe(..)
        | PlannedOp::Masked { .. }
        | PlannedOp::Smoothed { .. } => return None,
    })
}

/// A LUT's report line: `beyond` is what its `out_of_domain` scaled or
/// carried past the domain (whichever device counted it).
pub(crate) fn lut_line(
    lut: &Lut,
    name: &str,
    amount: f32,
    ood: OutOfDomain,
    beyond: u64,
) -> String {
    let beyond = match ood {
        OutOfDomain::Clamp => String::new(),
        OutOfDomain::ScaleHeadroom => {
            format!(": {beyond} pixels above the domain scaled into it")
        }
        OutOfDomain::ExtendSlope => format!(": {beyond} samples carried past the domain"),
    };
    format!(
        "{} {name}, amount {amount:.2}, {}{beyond}",
        lut::describe(lut),
        ood.name()
    )
}

/// A stage's space as its report names it.
pub(crate) fn stage_name(stage: &StagePlan) -> String {
    let mut space = stage.space.name();
    if stage.luma_assumed {
        space.push_str(" (luma weights assumed BT.709)");
    }
    space
}

/// How the ops `run_ops` is handed are named in a check (Pass 98): a list
/// at its field (`….ops[i]` each), or one op that is the field itself (a
/// smoothed op run again on its smoothed copy).
#[derive(Clone, Copy)]
enum Fields<'a> {
    List(&'a str),
    One(&'a str),
}

impl Fields<'_> {
    fn of(self, i: usize) -> String {
        match self {
            Fields::List(f) => format!("{f}.ops[{i}]"),
            Fields::One(f) => f.to_string(),
        }
    }
}

/// An ordered list of operations, on values already in their stage's space.
/// Called again, one level deep, for a masked group.
#[expect(clippy::too_many_arguments)]
fn run_ops(
    buf: &mut Vec<f32>,
    channels: u8,
    window: &Window,
    threads: usize,
    stage: &StagePlan,
    ops: &[PlannedOp],
    ctx: &mut Ctx,
    lines: &mut Vec<String>,
    coverage_out: &mut Vec<f32>,
    masks: &mut Vec<MaskReport>,
    probe: &mut ProbeRun,
    cancel: Cancel,
    checks: &crate::sanity::Checks,
    held: &mut HeldRun<'_>,
    fields: Fields<'_>,
) -> Result<(), PixlError> {
    let ch = channels as usize;
    let (width, height) = (window.width, window.height);
    let mut oi = 0;
    while let Some(op) = ops.get(oi) {
        // A plane in place of the picture, found (inside a group, or by an
        // op before): nothing after it is output.
        if probe.done() {
            return Ok(());
        }
        cancel.check("grade")?;
        // A run of pointwise ops is one walk.
        let run: Vec<Pointwise> = ops[oi..]
            .iter()
            .map_while(|op| pointwise_op(op, ch, ctx.luma, stage))
            .collect();
        if !run.is_empty() {
            let size = (width, height);
            let counted = walk(buf, ch, size, threads, &run, fields, oi, cancel, checks)?;
            for (op, counted) in run.iter().zip(counted) {
                ctx.clamped += counted.clamped;
                lines.push((op.line)(counted.beyond));
            }
            oi += run.len();
            continue;
        }
        let path = fields.of(oi);
        oi += 1;
        let line = match op {
            PlannedOp::Smoothed { op, plan } => {
                let input = copy_on(buf, &par::Threads::Scoped(threads as u32));
                let mut inner = Vec::new();
                // HslBands and PerceptualHsl decide on the input with its
                // chroma smoothed, and their field goes back onto the input
                // as it is (Pass 94a run R4).
                if plan.parts == crate::color::smoothing::Parts::Decision {
                    let size = (width as usize, height as usize);
                    let at = (window.x as usize, window.y as usize);
                    let copy = crate::color::smoothing::smooth_chroma(
                        &input, size, at, ctx.luma, plan, threads,
                    );
                    buf.copy_from_slice(&copy);
                    run_ops(
                        buf,
                        channels,
                        window,
                        threads,
                        stage,
                        std::slice::from_ref(op.as_ref()),
                        ctx,
                        &mut inner,
                        coverage_out,
                        masks,
                        probe,
                        cancel,
                        checks,
                        held,
                        Fields::One(&path),
                    )?;
                    cancel.check("grade")?;
                    let unchanged = buf
                        .iter()
                        .zip(&copy)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                    if unchanged {
                        buf.copy_from_slice(&input);
                        lines.push(format!(
                            "{}; not smoothed: the op changed nothing",
                            inner.join("; ")
                        ));
                        continue;
                    }
                    let ran = crate::color::smoothing::transfer(
                        buf, &copy, &input, size, ctx.luma, threads,
                    );
                    lines.push(format!(
                        "{}; {}",
                        inner.join("; "),
                        crate::color::smoothing::describe(plan, &ran)
                    ));
                    checks.after_op(
                        &path,
                        buf,
                        ch,
                        (width, height),
                        &crate::par::Threads::Scoped(threads as u32),
                    )?;
                    continue;
                }
                run_ops(
                    buf,
                    channels,
                    window,
                    threads,
                    stage,
                    std::slice::from_ref(op.as_ref()),
                    ctx,
                    &mut inner,
                    coverage_out,
                    masks,
                    probe,
                    cancel,
                    checks,
                    held,
                    Fields::One(&path),
                )?;
                cancel.check("grade")?;
                // An op at its identity touched no sample (item 15), and
                // nothing is smoothed, so none is touched now either.
                let unchanged = buf.len() == input.len()
                    && buf
                        .iter()
                        .zip(&input)
                        .all(|(a, b)| a.to_bits() == b.to_bits());
                if unchanged {
                    lines.push(format!(
                        "{}; not smoothed: the op changed nothing",
                        inner.join("; ")
                    ));
                    continue;
                }
                let ran = crate::color::smoothing::apply(
                    buf,
                    &input,
                    ch,
                    (width as usize, height as usize),
                    (window.x as usize, window.y as usize),
                    ctx.luma,
                    plan,
                    threads,
                );
                format!(
                    "{}; {}",
                    inner.join("; "),
                    crate::color::smoothing::describe(plan, &ran)
                )
            }
            PlannedOp::Masked { mask, opacity, ops } => {
                // The group's mask reads the values as the group *begins* —
                // the same rule a layer's mask follows, for the same reason.
                // A keyed mask moves them from the working space into its
                // own, so it is shown them out of the stage's.
                let mask_field = format!("{path}.mask");
                let mut seen = Cow::Borrowed(buf.as_slice());
                if mask.reads_picture() && stage.space_moves() {
                    leave_stage(stage, seen.to_mut(), channels, threads)?;
                }
                let evaluated = mask_run::evaluate_held(
                    mask,
                    &seen,
                    channels,
                    window,
                    threads,
                    ctx,
                    Some(mask_run::MaskHold {
                        field: &mask_field,
                        run: &mut *held,
                    }),
                )?;
                if probe.target == Some(Target::Group(probe.groups)) {
                    if !probe.beside {
                        probe.plane = Some(evaluated.plane);
                        return Ok(());
                    }
                    probe.plane = Some(evaluated.plane.clone());
                }
                probe.groups += 1;
                let mut mask_report = evaluated.report;
                let ran = evaluated.support.is_some() && *opacity > 0.0;
                // A group that selects nothing changes nothing and does not
                // run; a qualifier the probe wants inside it is keyed on a
                // copy, for the plane alone, and its qualifiers are counted
                // either way (a request counts every qualifier in place).
                let inside = qualifiers_in(ops);
                let wanted_inside = probe.qualifier_inside(inside);
                if !ran && !wanted_inside {
                    probe.qualifiers += inside;
                }
                if !ran && wanted_inside {
                    let mut copy = buf.clone();
                    let mut keyed = Ctx {
                        luma: ctx.luma,
                        clamped: 0,
                    };
                    run_ops(
                        &mut copy,
                        channels,
                        window,
                        threads,
                        stage,
                        ops,
                        &mut keyed,
                        &mut Vec::new(),
                        &mut Vec::new(),
                        &mut Vec::new(),
                        probe,
                        cancel,
                        &crate::sanity::OFF,
                        &mut HeldRun {
                            given: held.given,
                            made: Vec::new(),
                            hold_refines: false,
                        },
                        Fields::List(&path),
                    )?;
                    if probe.done() {
                        return Ok(());
                    }
                }
                let mut inner = Vec::new();
                let mut ran_over = MaskBounds {
                    x: 0,
                    y: 0,
                    width,
                    height,
                };
                if ran {
                    // The crop is padded by the inner operations' reaches,
                    // added (they run one after another, each reading the
                    // last one's output), so every pixel the mask selects
                    // has its whole window in it; and
                    // because the spatial operations sum exactly (see
                    // `PlannedOp::reach`), such a pixel gets the value a run
                    // over the whole frame gives it, bit for bit. Outside the
                    // support the weight is zero, so the padding's own
                    // (edge-affected) values are never blended in. An
                    // operation that measures the buffer keeps the group on
                    // the whole frame.
                    // A key the probe wants inside is the buffer's size: the
                    // group that holds it runs over all of it (the same
                    // pixels, by the exact sums above; held by
                    // `tests/inspect.rs`
                    // `beside_leaves_a_spatial_group_holding_the_key_as_it_was`).
                    let rect = match group_reach(ops, &path, held.given) {
                        _ if wanted_inside => None,
                        usize::MAX => None,
                        reach => mask.work_rect(evaluated.support, reach, width, height),
                    };
                    match rect {
                        // Only a part of the frame can change, and every
                        // operation's context fits inside the rectangle, so
                        // running over it gives the same pixels as running
                        // over all of it.
                        Some(rect) => {
                            let mut sub = crop(buf, ch, width, rect);
                            run_ops(
                                &mut sub,
                                channels,
                                &window.sub(rect),
                                threads,
                                stage,
                                ops,
                                ctx,
                                &mut inner,
                                coverage_out,
                                masks,
                                probe,
                                cancel,
                                checks,
                                held,
                                Fields::List(&path),
                            )?;
                            blend_rect(buf, &sub, ch, width, rect, &evaluated.plane, *opacity);
                            ran_over = rect;
                        }
                        None => {
                            let input = copy_on(buf, &par::Threads::Scoped(threads as u32));
                            run_ops(
                                buf,
                                channels,
                                window,
                                threads,
                                stage,
                                ops,
                                ctx,
                                &mut inner,
                                coverage_out,
                                masks,
                                probe,
                                cancel,
                                checks,
                                held,
                                Fields::List(&path),
                            )?;
                            let (input, plane, opacity) = (&input, &evaluated.plane, *opacity);
                            par::for_each_run(buf, ch, threads, |first, run| {
                                let inputs = &input[first * ch..first * ch + run.len()];
                                for (i, (px, inp)) in run
                                    .chunks_exact_mut(ch)
                                    .zip(inputs.chunks_exact(ch))
                                    .enumerate()
                                {
                                    let w = opacity * plane[first + i];
                                    if w <= 0.0 {
                                        px.copy_from_slice(inp);
                                    } else if w < 1.0 {
                                        for (c, &i0) in px.iter_mut().zip(inp.iter()) {
                                            *c = lerp_kept(i0, *c, w);
                                        }
                                    }
                                }
                            });
                        }
                    }
                }
                // Reported in the frame's pixels, like the mask's bounds.
                mask_report.ran_over = MaskBounds {
                    x: window.x + ran_over.x,
                    y: window.y + ran_over.y,
                    ..ran_over
                };
                let summary = format!(
                    "masked: {} component{}, coverage {:.1}% (weighted {:.1}%), opacity {opacity:.2}{}",
                    mask_report.components.len(),
                    if mask_report.components.len() == 1 {
                        ""
                    } else {
                        "s"
                    },
                    mask_report.coverage * 100.0,
                    mask_report.weighted_coverage * 100.0,
                    if !ran {
                        "; selected nothing, so the group did not run".to_string()
                    } else if ran_over.width != width || ran_over.height != height {
                        let r = mask_report.ran_over;
                        format!("; ran over {}x{} at {},{}", r.width, r.height, r.x, r.y)
                    } else {
                        String::new()
                    }
                );
                masks.push(mask_report);
                lines.push(summary);
                // The group's own operations read as its own, indented under it.
                for l in inner {
                    lines.push(format!("  {l}"));
                }
                checks.after_op(
                    &path,
                    buf,
                    ch,
                    (width, height),
                    &crate::par::Threads::Scoped(threads as u32),
                )?;
                continue;
            }
            PlannedOp::Qualifier { key, correction } => {
                let keyed = qualifier_key(buf, ch, window, key, ctx, threads);
                if probe.target == Some(Target::Qualifier(probe.qualifiers)) {
                    if !probe.beside {
                        probe.plane = Some(keyed);
                        return Ok(());
                    }
                    probe.plane = Some(keyed.clone());
                }
                probe.qualifiers += 1;
                let cover = apply_qualifier(buf, ch, &keyed, correction, ctx, threads);
                coverage_out.push(cover);
                qualifier_line(key, correction, cover)
            }
            PlannedOp::Tone(t, Some(b)) => {
                let how = apply_tone_on_base(buf, ch, window, t, b, ctx.luma, threads)?;
                format!(
                    "tone: highlights {:+.2}, shadows {:+.2}, whites {:+.2}, blacks {:+.2}; weights from {how}",
                    t.highlights, t.shadows, t.whites, t.blacks
                )
            }
            PlannedOp::Denoise(d) => {
                // Pixels keyed at the key's limit (Pass 98 C8).
                let keyed: usize = par::map_ranges(buf.len() / ch, threads, |first, count| {
                    buf[first * ch..(first + count) * ch]
                        .chunks_exact(ch)
                        .filter(|p| p.iter().any(|v| v.is_nan() || v.abs() > denoise::KEY_LIMIT))
                        .count()
                })
                .into_iter()
                .sum();
                // The frame's level count, whatever window this runs over.
                let frame = (window.frame_width, window.frame_height);
                let levels = denoise::levels(d.reach, frame.0 as usize, frame.1 as usize);
                let measures = denoise_measures(d).is_some();
                let given = match held.given {
                    Some(h) if measures => Some(held_denoise(h, &path, frame, levels, d, ch)?),
                    _ => None,
                };
                let out = denoise::apply_in(
                    buf,
                    ch,
                    (width as usize, height as usize),
                    (frame.0 as usize, frame.1 as usize),
                    d,
                    ctx.luma,
                    given,
                    threads,
                    cancel,
                    "grade",
                )?;
                if measures && held.given.is_none() && whole(window) {
                    held.made.push(crate::held::HeldEntry {
                        path: path.clone(),
                        frame,
                        value: crate::held::Held::Denoise {
                            levels: out.levels,
                            curves: Box::new(out.curves.clone()),
                        },
                    });
                }
                denoise_line(d, out.levels, &out.curves)
                    + &if keyed > 0 {
                        format!("; {keyed} px beyond ±{} keyed there", denoise::KEY_LIMIT)
                    } else {
                        String::new()
                    }
            }
            PlannedOp::Sharpen(v) => detail::sharpen(buf, ch, window, v, ctx.luma, threads)?,
            PlannedOp::LocalContrast(v, _) => {
                let tones = (v.amount != 0.0)
                    .then(|| tone_plane(buf, ch, stage, threads))
                    .transpose()?
                    .flatten();
                with_tones(
                    detail::local_contrast(
                        buf,
                        ch,
                        window,
                        v,
                        ctx.luma,
                        tones.as_deref(),
                        threads,
                    )?,
                    stage,
                    tones.is_some(),
                )
            }
            PlannedOp::Dehaze(v) => {
                let frame = (window.frame_width, window.frame_height);
                let radius_px = detail::dehaze_radius_px(v, window);
                let given = match held.given {
                    Some(h) if dehaze_measures(v).is_some() => {
                        Some(held_dehaze(h, &path, frame, radius_px, v)?)
                    }
                    _ => None,
                };
                let (line, light) =
                    detail::dehaze_held(buf, ch, window, v, ctx.luma, given, threads)?;
                if let Some(light) = light
                    && held.given.is_none()
                    && whole(window)
                {
                    held.made.push(crate::held::HeldEntry {
                        path: path.clone(),
                        frame,
                        value: crate::held::Held::Dehaze { radius_px, light },
                    });
                }
                line
            }
            PlannedOp::Vignette(v) => {
                let protects = matches!(v.style, VignetteStyle::Exposure { highlights } if highlights > 0.0)
                    && v.amount < 0.0;
                let tones = protects
                    .then(|| tone_plane(buf, ch, stage, threads))
                    .transpose()?
                    .flatten();
                with_tones(
                    effects::vignette(buf, ch, window, v, ctx.luma, tones.as_deref(), threads)?,
                    stage,
                    tones.is_some(),
                )
            }
            PlannedOp::Grain(v) => {
                let tones = (v.amount != 0.0 || v.chroma.amount != 0.0)
                    .then(|| tone_plane(buf, ch, stage, threads))
                    .transpose()?
                    .flatten();
                with_tones(
                    effects::grain(buf, ch, window, v, ctx.luma, tones.as_deref(), threads)?,
                    stage,
                    tones.is_some(),
                )
            }
            PlannedOp::ColourGrade(v) => {
                let tones = (!effects::color_grade_is_identity(v))
                    .then(|| tone_plane(buf, ch, stage, threads))
                    .transpose()?
                    .flatten();
                with_tones(
                    effects::color_grade(buf, ch, window, v, ctx.luma, tones.as_deref(), threads)?,
                    stage,
                    tones.is_some(),
                )
            }
            PlannedOp::Halation { op, colour, .. } => {
                let tones = (op.amount != 0.0)
                    .then(|| tone_plane(buf, ch, stage, threads))
                    .transpose()?
                    .flatten();
                with_tones(
                    crate::color::glow::halation(
                        buf,
                        ch,
                        window,
                        op,
                        *colour,
                        ctx.luma,
                        tones.as_deref(),
                        threads,
                    )?,
                    stage,
                    tones.is_some(),
                )
            }
            PlannedOp::Bloom { op, colour, .. } => {
                let reads = op.amount != 0.0
                    && matches!(
                        op.source,
                        crate::color::grade::BloomSource::Highlights { .. }
                    );
                let tones = reads
                    .then(|| tone_plane(buf, ch, stage, threads))
                    .transpose()?
                    .flatten();
                with_tones(
                    crate::color::glow::bloom(
                        buf,
                        ch,
                        window,
                        op,
                        *colour,
                        ctx.luma,
                        tones.as_deref(),
                        threads,
                    )?,
                    stage,
                    tones.is_some(),
                )
            }
            PlannedOp::GaussianBlur(g) => detail::gaussian_blur(buf, ch, window, g, threads)?,
            PlannedOp::MotionBlur(m) => detail::motion_blur(buf, ch, window, m, threads)?,
            PlannedOp::HighPass(h) => detail::high_pass(buf, ch, window, h, threads)?,
            PlannedOp::Defringe(d, _) => effects::defringe(buf, ch, window, d, ctx.luma, threads)?,
            PlannedOp::Lut { .. }
            | PlannedOp::Primary(_)
            | PlannedOp::Tone(_, None)
            | PlannedOp::WhiteBalance { .. }
            | PlannedOp::Vibrance(_)
            | PlannedOp::LumaPrimary(_)
            | PlannedOp::GainBalance { .. }
            | PlannedOp::ParametricCurve(_)
            | PlannedOp::Curves(_)
            | PlannedOp::HslBands(_)
            | PlannedOp::PerceptualHsl(..)
            | PlannedOp::Cdl(_)
            | PlannedOp::Density(..)
            | PlannedOp::Levels(_)
            | PlannedOp::Threshold(_)
            | PlannedOp::Posterize(_)
            | PlannedOp::GradientMap(_)
            | PlannedOp::SelectiveColour(_)
            | PlannedOp::AddColour { .. }
            | PlannedOp::Fill { .. }
            | PlannedOp::LogWheels(_)
            | PlannedOp::ChannelMixer(_) => {
                return Err(PixlError::invariant(
                    &path,
                    "a pointwise op outside its walk",
                ));
            }
        };
        lines.push(line);
        checks.after_op(
            &path,
            buf,
            ch,
            (width, height),
            &crate::par::Threads::Scoped(threads as u32),
        )?;
    }
    Ok(())
}

/// `input + w × (result − input)`, except that a sample the layer or group
/// left where it was stays bit-identical: `x + w·0` would turn a `−0.0`
/// into `+0.0`, and an identity here is bit-exact or it is not an identity.
#[inline]
fn lerp_kept(input: f32, result: f32, w: f32) -> f32 {
    if result == input {
        input
    } else {
        input + w * (result - input)
    }
}

/// Copy a rectangle out of an interleaved buffer.
fn crop(buf: &[f32], ch: usize, width: u32, rect: MaskBounds) -> Vec<f32> {
    let stride = width as usize * ch;
    let row = rect.width as usize * ch;
    let mut out = Vec::with_capacity(row * rect.height as usize);
    for y in 0..rect.height as usize {
        let start = (rect.y as usize + y) * stride + rect.x as usize * ch;
        out.extend_from_slice(&buf[start..start + row]);
    }
    out
}

/// Write a rectangle's samples back into an interleaved buffer: the inverse
/// of [`crop`].
fn paste(buf: &mut [f32], sub: &[f32], ch: usize, width: u32, rect: MaskBounds) {
    let stride = width as usize * ch;
    let row = rect.width as usize * ch;
    for (y, src) in sub
        .chunks_exact(row.max(1))
        .enumerate()
        .take(rect.height as usize)
    {
        let start = (rect.y as usize + y) * stride + rect.x as usize * ch;
        buf[start..start + row].copy_from_slice(src);
    }
}

/// A rectangle's bits out of one bit per pixel of a `width`-wide buffer
/// (pixel `i` at bit `i % 64` of word `i / 64`, the guard's record), in the
/// same layout for the rectangle's own pixels.
fn crop_bits(bits: &[u64], width: u32, rect: MaskBounds) -> Vec<u64> {
    let (w, h) = (rect.width as usize, rect.height as usize);
    let mut out = vec![0u64; (w * h).div_ceil(64)];
    let mut k = 0usize;
    for y in 0..h {
        let row = (rect.y as usize + y) * width as usize + rect.x as usize;
        for i in row..row + w {
            out[k / 64] |= (bits[i / 64] >> (i % 64) & 1) << (k % 64);
            k += 1;
        }
    }
    out
}

/// Write a rectangle's bits (in [`crop_bits`]'s layout) back into the
/// frame's record: the inverse of [`crop_bits`]. Only the rectangle's bits
/// are written.
fn paste_bits(bits: &mut [u64], sub: &[u64], width: u32, rect: MaskBounds) {
    let (w, h) = (rect.width as usize, rect.height as usize);
    let mut k = 0usize;
    for y in 0..h {
        let row = (rect.y as usize + y) * width as usize + rect.x as usize;
        for i in row..row + w {
            let bit = sub[k / 64] >> (k % 64) & 1;
            bits[i / 64] = (bits[i / 64] & !(1u64 << (i % 64))) | (bit << (i % 64));
            k += 1;
        }
    }
}

/// Blend a rectangle's worth of result back through the full-frame mask.
///
/// Only the rectangle is written. Outside it the mask is zero by construction,
/// so those samples keep the values they already had — which is exactly what a
/// full-frame run would have left them at.
fn blend_rect(
    buf: &mut [f32],
    sub: &[f32],
    ch: usize,
    width: u32,
    rect: MaskBounds,
    plane: &[f32],
    opacity: f32,
) {
    let stride = width as usize * ch;
    let row = rect.width as usize * ch;
    for y in 0..rect.height as usize {
        let dst_row = (rect.y as usize + y) * stride + rect.x as usize * ch;
        let src_row = y * row;
        for x in 0..rect.width as usize {
            let w = opacity * plane[(rect.y as usize + y) * width as usize + rect.x as usize + x];
            if w <= 0.0 {
                continue;
            }
            let d = dst_row + x * ch;
            let sp = src_row + x * ch;
            if w >= 1.0 {
                buf[d..d + ch].copy_from_slice(&sub[sp..sp + ch]);
            } else {
                for c in 0..ch {
                    buf[d + c] = lerp_kept(buf[d + c], sub[sp + c], w);
                }
            }
        }
    }
}

// ── Shared maths ─────────────────────────────────────────────────────────────

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    if x <= a {
        0.0
    } else if x >= b {
        1.0
    } else {
        let t = (x - a) / (b - a);
        t * t * (3.0 - 2.0 * t)
    }
}

/// HSV of a non-negative RGB triple: hue in degrees `0..360` (0 for a neutral),
/// saturation `0..=1`, value = max.
#[inline]
pub(crate) fn rgb_to_hsv(px: &[f32]) -> (f32, f32, f32) {
    let (r, g, b) = (px[0], px[1], px[2]);
    let max = r.max(g).max(b);
    let min = r.min(g).min(b);
    let c = max - min;
    let s = if max > 0.0 { c / max } else { 0.0 };
    let h = if c <= 0.0 {
        0.0
    } else if max == r {
        60.0 * ((g - b) / c).rem_euclid(6.0)
    } else if max == g {
        60.0 * ((b - r) / c + 2.0)
    } else {
        60.0 * ((r - g) / c + 4.0)
    };
    (h.rem_euclid(360.0), s, max)
}

#[inline]
fn hsv_to_rgb(h: f32, s: f32, v: f32, px: &mut [f32]) {
    let h = h.rem_euclid(360.0) / 60.0;
    let c = v * s;
    let x = c * (1.0 - (h.rem_euclid(2.0) - 1.0).abs());
    let m = v - c;
    let (r, g, b) = match h as u32 {
        0 => (c, x, 0.0),
        1 => (x, c, 0.0),
        2 => (0.0, c, x),
        3 => (0.0, x, c),
        4 => (x, 0.0, c),
        _ => (c, 0.0, x),
    };
    px[0] = r + m;
    px[1] = g + m;
    px[2] = b + m;
}

/// Scale a pixel's chroma about its luminance.
#[inline]
pub(crate) fn scale_chroma(px: &mut [f32], l: f32, factor: f32) {
    for c in px.iter_mut() {
        *c = l + (*c - l) * factor;
    }
}

// ── Primary ──────────────────────────────────────────────────────────────────

/// Every step is skipped at its identity value, so an identity primary leaves
/// each sample bit-identical rather than moved by a rounding through a pivot.
///
/// `m` is `2^exposure`, hoisted by the caller so it is not raised per pixel.
fn apply_primary(px: &mut [f32], p: &Primary, m: f32, ctx: &mut Ctx) {
    let lift = p.lift.as_array();
    let gain = p.gain.as_array();
    let gamma = p.gamma.as_array();
    for (i, v) in px.iter_mut().enumerate() {
        if p.exposure != 0.0 {
            *v *= m;
        }
        if lift[i] != 0.0 || gain[i] != 1.0 {
            *v = lift[i] + *v * (gain[i] - lift[i]);
        }
        // Pass 126b: below 0 the gamma curve is the identity,
        // continuous at 0; a negative sample passes through, not floored.
        if gamma[i] != 1.0 && *v >= 0.0 {
            *v = v.powf(1.0 / gamma[i]);
        }
        if p.contrast != 1.0 {
            *v = p.contrast_pivot + (*v - p.contrast_pivot) * p.contrast;
        }
    }
    if px.len() == 3 {
        if p.saturation != 1.0 {
            let l = ctx.luma(px);
            scale_chroma(px, l, p.saturation);
        }
        if p.hue_shift.rem_euclid(360.0) != 0.0 {
            let shift = p.hue_shift;
            rotate_in_gamut(px, |h, _| h + shift);
        }
    }
}

/// A qualifier's report line, `cover` the share of the picture it keys.
pub(crate) fn qualifier_line(key: &HslKey, correction: &Primary, cover: f32) -> String {
    format!(
        "qualifier: {} → primary: {}; coverage {:.1}%",
        describe_key(key),
        describe_primary(correction),
        cover * 100.0
    )
}

/// A perceptual HSL's report line, `outside` the pixels it cannot hold.
pub(crate) fn perceptual_line(h: &HslBands, outside: u64) -> String {
    format!(
        "perceptual hsl (ICtCp, calibrated): {}; {outside} pixels outside \
         Rec.2020's LMS cone left as they were",
        describe_bands(&h.bands())
    )
}

/// A density's report line, `outside` as [`perceptual_line`]'s.
pub(crate) fn density_line(d: &Density, outside: u64) -> String {
    let b = d.bands;
    format!(
        "density (ICtCp): amount {:+.2} stop(s) at chroma {}, bands red {:+.2} orange {:+.2} yellow {:+.2} green {:+.2} aqua {:+.2} blue {:+.2} purple {:+.2} magenta {:+.2}; {outside} pixels outside Rec.2020's LMS cone left as they were",
        d.amount,
        crate::color::perceptual::DENSITY_CHROMA,
        b.red,
        b.orange,
        b.yellow,
        b.green,
        b.aqua,
        b.blue,
        b.purple,
        b.magenta
    )
}

fn describe_primary(p: &Primary) -> String {
    format!(
        "exposure {:+.2}, lift {}, gamma {}, gain {}, contrast {:.3} about {:.3}, saturation {:.3}, hue {:+.1}°",
        p.exposure,
        rgb_str(p.lift),
        rgb_str(p.gamma),
        rgb_str(p.gain),
        p.contrast,
        p.contrast_pivot,
        p.saturation,
        p.hue_shift
    )
}

fn rgb_str(v: Rgb) -> String {
    format!("({:.3}, {:.3}, {:.3})", v.r, v.g, v.b)
}

// ── Qualifier ────────────────────────────────────────────────────────────────

/// Weight of one band at distance `d` from its centre.
#[inline]
pub(crate) fn band_weight(d: f32, band: &KeyBand) -> f32 {
    let half = band.width / 2.0;
    if d <= half {
        1.0
    } else if band.softness <= 0.0 || d >= half + band.softness {
        0.0
    } else {
        let t = 1.0 - (d - half) / band.softness;
        t * t * (3.0 - 2.0 * t)
    }
}

pub(crate) fn key_weight(px: &[f32], key: &HslKey, ctx: &Ctx) -> f32 {
    let mut w = 1.0;
    if px.len() == 3 {
        let (h, s, v) = rgb_to_hsv(px);
        let neutral = v <= 0.0 || s <= 0.0;
        if let Some(band) = &key.hue {
            // A neutral pixel has no hue, so a hue band never selects it.
            if neutral {
                return 0.0;
            }
            let d = (h - band.centre).rem_euclid(360.0);
            let d = d.min(360.0 - d);
            w *= band_weight(d, band);
        }
        if let Some(band) = &key.saturation {
            w *= band_weight((s - band.centre).abs(), band);
        }
    }
    if let Some(band) = &key.luma {
        w *= band_weight((ctx.luma(px) - band.centre).abs(), band);
    }
    w
}

/// A qualifier's key over `buf` (which is `window` of the frame):
/// `key_weight` per pixel, inverted when `key.invert`, then blurred by
/// `blur_radius` (checked against the frame at plan time). What
/// `Inspect::QualifierKey` outputs, and what [`apply_qualifier`] applies
/// the correction through.
fn qualifier_key(
    buf: &[f32],
    ch: usize,
    window: &Window,
    key: &HslKey,
    ctx: &Ctx,
    threads: usize,
) -> Vec<f32> {
    let (w, h) = (window.width as usize, window.height as usize);
    let mut mask = vec![0f32; buf.len() / ch];
    {
        let src: &[f32] = buf;
        let keyed = Ctx {
            luma: ctx.luma,
            clamped: 0,
        };
        par::for_each_run(&mut mask, 1, threads, |first, run| {
            let pixels = &src[first * ch..(first + run.len()) * ch];
            for (m, px) in run.iter_mut().zip(pixels.chunks_exact(ch)) {
                let k = key_weight(px, key, &keyed);
                *m = if key.invert { 1.0 - k } else { k };
            }
        });
    }
    if key.blur_radius > 0 {
        // The same filter a mask component feathers with, and the same edge
        // rule: `Zero` beyond the frame's own edges (what a key has always
        // done, so a full frame is bit-identical to before), the taps it has
        // where a region's context stops short of them. The sums are exact,
        // so a region whose margin covers the reach (3 × radius) keys its
        // output rectangle exactly as the full frame does, at any thread
        // count.
        mask_raster::feather(
            &mut mask,
            w,
            h,
            key.blur_radius as usize,
            mask_raster::Edges::of(window, FeatherEdge::Zero),
            threads,
        );
    }
    mask
}

/// Apply `correction` through a qualifier's key (`mask`, from
/// [`qualifier_key`]). Returns the fraction of the buffer the key selected.
fn apply_qualifier(
    buf: &mut [f32],
    ch: usize,
    mask: &[f32],
    correction: &Primary,
    ctx: &mut Ctx,
    threads: usize,
) -> f32 {
    let selected = mask.iter().filter(|&&m| m > 0.001).count();
    let coverage = selected as f32 / mask.len().max(1) as f32;
    // An identity correction: the key still ran, so its coverage is still
    // reported, but there is nothing to write.
    if correction.is_identity() {
        return coverage;
    }

    let gain = 2f32.powf(correction.exposure);
    let luma = ctx.luma;
    let clamped = par::map_runs(buf, ch, threads, |first, run| {
        let mut local = Ctx { luma, clamped: 0 };
        let mut scratch = [0f32; 3];
        for (px, &m) in run.chunks_exact_mut(ch).zip(mask[first..].iter()) {
            if m <= 0.0 {
                continue;
            }
            let corrected = &mut scratch[..ch];
            corrected.copy_from_slice(px);
            apply_primary(corrected, correction, gain, &mut local);
            for (c, &out) in px.iter_mut().zip(corrected.iter()) {
                // `lerp_kept`, as every other composite: a sample the
                // correction left numerically unchanged stays bit-identical
                // (`x + m·0` would turn -0.0 into +0.0).
                *c = if m >= 1.0 { out } else { lerp_kept(*c, out, m) };
            }
        }
        local.clamped
    });
    ctx.clamped += clamped.iter().sum::<u64>();
    coverage
}

fn describe_key(key: &HslKey) -> String {
    let band = |b: &Option<KeyBand>, unit: &str| match b {
        Some(b) => format!(
            "{:.3}{unit} ±{:.3}{unit} soft {:.3}{unit}",
            b.centre,
            b.width / 2.0,
            b.softness
        ),
        None => "any".to_string(),
    };
    format!(
        "hue {}, sat {}, luma {}, blur {}px{}",
        band(&key.hue, "°"),
        band(&key.saturation, ""),
        band(&key.luma, ""),
        key.blur_radius,
        if key.invert { ", inverted" } else { "" }
    )
}

// ── Denoise ──────────────────────────────────────────────────────────────────

/// Denoise's report line over `levels` levels, with the noise its planes were
/// shrunk at.
pub(crate) fn denoise_line(d: &Denoise, levels: usize, curves: &denoise::Curves) -> String {
    let [luma, a, b] = curves;
    let reports = |planes: &[&Option<denoise::Curve>]| {
        planes
            .iter()
            .map(|c| c.as_ref().map(denoise::Curve::report))
            .collect::<Option<Vec<_>>>()
    };
    format!(
        "denoise: reach {:.4} ({levels} levels, {} px), luminance {}, colour {}",
        d.reach,
        denoise::reach_px(levels),
        describe_denoise_half(d.luminance, d.luminance_detail, reports(&[luma])),
        describe_denoise_half(d.colour, d.colour_detail, reports(&[a, b])),
    )
}

/// One half of the denoise report line: the strength, the detail setting and
/// each plane's noise — its shape across bands (finest first, `/` between
/// bands), then per brightness bin its level, flat tiles of tiles and
/// amplitude (bins split by `;`); a value held below what it read shows
/// `(read r)`; planes split by `|` — or `off`.
fn describe_denoise_half(amount: f32, detail: f32, noise: Option<Vec<PlaneNoise>>) -> String {
    let held = |u: f32, r: f32| {
        if u < r {
            format!("{u:.4} (read {r:.4})")
        } else {
            format!("{u:.4}")
        }
    };
    match noise {
        Some(planes) => {
            let measured: Vec<String> = planes
                .iter()
                .map(|p| {
                    let shape: Vec<String> = p
                        .shape
                        .iter()
                        .zip(&p.shape_read)
                        .map(|(&u, &r)| held(u, r))
                        .collect();
                    let bins: Vec<String> = p
                        .bins
                        .iter()
                        .map(|b| {
                            format!(
                                "{:.4} ({}/{} tiles): {}",
                                b.level,
                                b.flat_tiles,
                                b.tiles,
                                held(b.amplitude, b.amplitude_read)
                            )
                        })
                        .collect();
                    format!(
                        "shape {}, amplitude by level [{}]",
                        shape.join("/"),
                        bins.join("; ")
                    )
                })
                .collect();
            format!("{amount:.2} (detail {detail:.2}, {})", measured.join(" | "))
        }
        None => "off".to_string(),
    }
}

// ── Tone ─────────────────────────────────────────────────────────────────────

/// Tone's bands, each a `smoothstep(lo, hi, l)` ramp, and its two scales
/// (shadows and highlights, then blacks and whites). Named so the GPU
/// spike's prelude is generated from them (Pass 105).
pub(crate) const TONE_BLACKS: [f32; 2] = [0.00, 0.30];
pub(crate) const TONE_SHADOWS: [f32; 2] = [0.15, 0.65];
pub(crate) const TONE_HIGHLIGHTS: [f32; 2] = [0.35, 0.85];
pub(crate) const TONE_WHITES: [f32; 2] = [0.70, 1.00];
pub(crate) const TONE_SCALES: [f32; 2] = [0.25, 0.15];

/// The offset [`Tone`]'s bands add at luma `l`.
fn tone_delta(t: &Tone, l: f32) -> f32 {
    let w_blacks = 1.0 - smoothstep(TONE_BLACKS[0], TONE_BLACKS[1], l);
    let w_shadows = 1.0 - smoothstep(TONE_SHADOWS[0], TONE_SHADOWS[1], l);
    let w_highlights = smoothstep(TONE_HIGHLIGHTS[0], TONE_HIGHLIGHTS[1], l);
    let w_whites = smoothstep(TONE_WHITES[0], TONE_WHITES[1], l);
    TONE_SCALES[0] * (t.shadows * w_shadows + t.highlights * w_highlights)
        + TONE_SCALES[1] * (t.blacks * w_blacks + t.whites * w_whites)
}

fn apply_tone(px: &mut [f32], t: &Tone, ctx: &Ctx) {
    let delta = tone_delta(t, ctx.luma(px));
    // A zero offset adds nothing — and `x + 0` would turn -0.0 into +0.0.
    if delta != 0.0 {
        for c in px.iter_mut() {
            *c += delta;
        }
    }
}

/// [`Tone`] with its weights read from a base (Pass 106b): the luma plane,
/// filtered by itself with the frame-anchored fast guided filter (so a
/// pixel [`detail::fast_guided_reach`] inside the buffer gets the frame's
/// value), then each pixel moved by the offset at its base. Two planes of
/// one sample a pixel beside the buffer.
fn apply_tone_on_base(
    buf: &mut [f32],
    ch: usize,
    window: &Window,
    t: &Tone,
    base: &PlannedBase,
    luma: [f32; 3],
    threads: usize,
) -> Result<String, PixlError> {
    let (w, h) = (window.width as usize, window.height as usize);
    let reader = Ctx { luma, clamped: 0 };
    let mut l = vec![0.0f32; w * h];
    {
        let src: &[f32] = buf;
        par::for_each_run(&mut l, 1, threads, |first, run| {
            for (i, v) in run.iter_mut().enumerate() {
                let p = (first + i) * ch;
                *v = reader.luma(&src[p..p + ch]);
            }
        });
    }
    let at = (window.x as usize, window.y as usize);
    let (base, how) = match *base {
        PlannedBase::Guided { radius_px, epsilon } => {
            let mut b = l.clone();
            detail::fast_guided(&l, &mut b, w, h, at, radius_px, epsilon, threads);
            (
                b,
                format!("a guided base (radius {radius_px} px, ε {epsilon:.4})"),
            )
        }
        PlannedBase::LocalLaplacian {
            depth,
            sigma,
            spacing,
        } => {
            let (b, lv) = laplacian::base(&l, (w, h), at, depth, sigma, spacing, threads)?;
            (
                b,
                format!(
                    "a local Laplacian base (depth {} of {depth}, {} px, σ {sigma}, spacing {spacing}; {} levels over luma {:.4}..{:.4})",
                    lv.depth,
                    1u64 << lv.depth,
                    lv.built,
                    lv.lo,
                    lv.hi
                ),
            )
        }
    };
    par::for_each_run(buf, ch, threads, |first, run| {
        for (i, px) in run.chunks_exact_mut(ch).enumerate() {
            let delta = tone_delta(t, base[first + i]);
            if delta != 0.0 {
                for c in px.iter_mut() {
                    *c += delta;
                }
            }
        }
    });
    Ok(how)
}

// ── White balance ────────────────────────────────────────────────────────────

/// Kim et al.'s cubic-spline approximation of the Planckian locus, valid from
/// 1667 K to 25000 K.
/// Kim et al.'s Planckian locus from 1667 K to 4000 K, the range
/// [`locus_uv`] reads it over. Their two y pieces step 5.1e-6 apart at
/// 2222 K; the lower one is shifted to meet the upper, as [`locus_uv`]
/// shifts the whole locus to meet the daylight one at 4000 K, so the slider
/// has no step (proofs/pixlrgb `Joins.lean`).
fn planckian_xy(t: f64) -> [f64; 2] {
    let kim_x =
        |t: f64| -0.2661239e9 / t.powi(3) - 0.2343589e6 / t.powi(2) + 0.8776956e3 / t + 0.179910;
    let below =
        |x: f64| -1.1063814 * x.powi(3) - 1.34811020 * x.powi(2) + 2.18555832 * x - 0.20219683;
    let above =
        |x: f64| -0.9549476 * x.powi(3) - 1.37418593 * x.powi(2) + 2.09137015 * x - 0.16748867;
    let x = kim_x(t);
    let y = if t <= 2222.0 {
        let join = kim_x(2222.0);
        below(x) + (above(join) - below(join))
    } else {
        above(x)
    };
    [x, y]
}

/// The CIE daylight locus (the D illuminants), defined from 4000 K to 25000 K.
/// D65 lies on it, not on the Planckian locus, which is why it is the reference.
/// Its two x pieces step 4.6e-7 apart at 7000 K; the upper one is shifted
/// to meet the lower, which holds D65.
fn daylight_xy(t: f64) -> [f64; 2] {
    let below = |t: f64| 0.244063 + 0.09911e3 / t + 2.9678e6 / t.powi(2) - 4.6070e9 / t.powi(3);
    let above = |t: f64| 0.237040 + 0.24748e3 / t + 1.9018e6 / t.powi(2) - 2.0064e9 / t.powi(3);
    let x = if t <= 7000.0 {
        below(t)
    } else {
        above(t) + (below(7000.0) - above(7000.0))
    };
    let y = -3.000 * x * x + 2.870 * x - 0.275;
    [x, y]
}

fn xy_to_uv(xy: [f64; 2]) -> [f64; 2] {
    let d = -2.0 * xy[0] + 12.0 * xy[1] + 3.0;
    [4.0 * xy[0] / d, 6.0 * xy[1] / d]
}

fn uv_to_xy(uv: [f64; 2]) -> [f64; 2] {
    let d = 2.0 * uv[0] - 8.0 * uv[1] + 4.0;
    [3.0 * uv[0] / d, 2.0 * uv[1] / d]
}

/// The illuminant locus in CIE 1960 `uv`: the daylight locus from 4000 K up,
/// and below it the Planckian locus shifted by the constant offset that makes
/// the two meet at 4000 K, so the slider has no step.
fn locus_uv(t: f64) -> [f64; 2] {
    if t >= 4000.0 {
        return xy_to_uv(daylight_xy(t));
    }
    let join_d = xy_to_uv(daylight_xy(4000.0));
    let join_p = xy_to_uv(planckian_xy(4000.0));
    let p = xy_to_uv(planckian_xy(t));
    [p[0] + join_d[0] - join_p[0], p[1] + join_d[1] - join_p[1]]
}

/// The unit normal to the locus at `kelvin`, oriented toward positive Δuv
/// (green, higher v): the direction `tint` moves a white. Taken from the
/// chord between `kelvin ± 1`, clamped to the locus's range.
fn locus_normal(kelvin: f64) -> [f64; 2] {
    let (t0, t1) = ((kelvin - 1.0).max(1667.0), (kelvin + 1.0).min(25000.0));
    let (a, b) = (locus_uv(t0), locus_uv(t1));
    let tangent = [b[0] - a[0], b[1] - a[1]];
    let mut normal = [-tangent[1], tangent[0]];
    let len = (normal[0] * normal[0] + normal[1] * normal[1]).sqrt();
    if len > 0.0 {
        normal = [normal[0] / len, normal[1] / len];
    }
    if normal[1] < 0.0 {
        normal = [-normal[0], -normal[1]];
    }
    normal
}

/// The white a temperature and tint name, as XYZ with Y = 1.
pub(crate) fn white_xyz(kelvin: f64, tint: f64) -> [f64; 3] {
    let uv = locus_uv(kelvin);
    let normal = locus_normal(kelvin);
    // `tint` is the illuminant's Δuv with the CIE sign (positive above the
    // locus, toward green); adapting a green-shifted illuminant to D65 pushes
    // the picture toward magenta, which is what a positive tint slider does.
    let uv = [uv[0] + tint * normal[0], uv[1] + tint * normal[1]];
    let xy = uv_to_xy(uv);
    [xy[0] / xy[1], 1.0, (1.0 - xy[0] - xy[1]) / xy[1]]
}

/// The temperature and tint whose [`white_xyz`] is the chromaticity `xy` —
/// the inverse of the `WhiteBalance` op's model, so a host can put a file's
/// as-shot white on the same two sliders.
///
/// A numeric search, stated: in CIE 1960 `uv` the answer is the temperature
/// `T` whose locus normal (the one [`white_xyz`] moves along) passes through
/// the target, i.e. the root of `f(T) = (target − locus(T)) · tangent(T)`,
/// and the tint is the signed distance `(target − locus(T)) · normal(T)`.
/// `f` is sampled every 0.5 mired from 25000 K (40 mired) to 1667 K, every
/// sign change is refined by bisection to 1e-10 mired, and of those roots
/// the one nearest the target — the smallest `|tint|` — is the answer. So
/// `white_xyz(temperature_tint(xy))` is `xy` again to the precision of the
/// arithmetic, which the tests check.
///
/// `None` when the target's nearest foot on the locus lies outside
/// 1667–25000 K, or its tint outside the op's ±0.1: a white no
/// `WhiteBalance` could name.
pub(crate) fn temperature_tint(xy: [f64; 2]) -> Option<(f64, f64)> {
    if !(xy[0].is_finite() && xy[1].is_finite() && xy[1] > 0.0) {
        return None;
    }
    let target = xy_to_uv(xy);
    let offset = |t: f64| {
        let p = locus_uv(t);
        [target[0] - p[0], target[1] - p[1]]
    };
    // Along the tangent: the normal turned a quarter.
    let f = |mired: f64| {
        let t = 1e6 / mired;
        let n = locus_normal(t);
        let d = offset(t);
        d[0] * n[1] - d[1] * n[0]
    };
    let (lo, hi): (f64, f64) = (1e6 / 25000.0, 1e6 / 1667.0);
    let steps = ((hi - lo) / 0.5).ceil() as usize;
    let at = |i: usize| (lo + (hi - lo) * i as f64 / steps as f64).min(hi);

    let mut best: Option<(f64, f64)> = None;
    let mut consider = |mired: f64| {
        let t = 1e6 / mired;
        let n = locus_normal(t);
        let d = offset(t);
        let tint = d[0] * n[0] + d[1] * n[1];
        if best.is_none_or(|(_, bt)| tint.abs() < bt.abs()) {
            best = Some((t, tint));
        }
    };
    let mut prev = (at(0), f(at(0)));
    for i in 1..=steps {
        let m = at(i);
        let v = f(m);
        if prev.1 == 0.0 {
            consider(prev.0);
        } else if v != 0.0 && prev.1.signum() != v.signum() {
            // Bisection keeps `f(a)` and `f(b)` of opposite signs.
            let (mut a, mut fa, mut b) = (prev.0, prev.1, m);
            while b - a > 1e-10 {
                let mid = 0.5 * (a + b);
                let fm = f(mid);
                if fm == 0.0 {
                    (a, b) = (mid, mid);
                    break;
                }
                if fm.signum() == fa.signum() {
                    (a, fa) = (mid, fm);
                } else {
                    b = mid;
                }
            }
            consider(0.5 * (a + b));
        }
        prev = (m, v);
    }
    if prev.1 == 0.0 {
        consider(prev.0);
    }
    let (t, tint) = best?;
    ((1667.0..=25000.0).contains(&t) && tint.abs() <= 0.1).then_some((t, tint))
}

#[cfg(test)]
mod white_point_tests {
    use super::*;

    fn xy_of(xyz: [f64; 3]) -> [f64; 2] {
        let s = xyz[0] + xyz[1] + xyz[2];
        [xyz[0] / s, xyz[1] / s]
    }

    #[test]
    fn temperature_and_tint_invert_the_white_balance_model() {
        let mut worst: f64 = 0.0;
        let mut t = 2000.0;
        while t <= 20000.0 {
            for tint in [-0.03, -0.01, 0.0, 0.004, 0.017, 0.03] {
                let xy = xy_of(white_xyz(t, tint));
                let (t2, tint2) = temperature_tint(xy)
                    .unwrap_or_else(|| panic!("{t} K tint {tint} found no white"));
                let back = xy_of(white_xyz(t2, tint2));
                let err = (back[0] - xy[0]).abs().max((back[1] - xy[1]).abs());
                worst = worst.max(err);
                assert!(
                    err < 1e-9,
                    "{t} K tint {tint}: xy {xy:?} came back as {back:?}"
                );
                assert!((t2 - t).abs() < 1e-3 * t, "{t} K came back as {t2} K");
                assert!(
                    (tint2 - tint).abs() < 1e-6,
                    "tint {tint} came back as {tint2}"
                );
            }
            t *= 1.07;
        }
        assert!(worst < 1e-9, "worst round trip {worst}");
    }

    #[test]
    fn d65_is_6504_kelvin_and_no_tint_and_nonsense_is_none() {
        let (t, tint) = temperature_tint(xy_of(white_xyz(6504.0, 0.0))).unwrap();
        assert!((t - 6504.0).abs() < 0.01, "{t}");
        assert!(tint.abs() < 1e-9, "{tint}");
        // Far off the locus (a saturated green), and not a colour at all.
        assert!(temperature_tint([0.2, 0.7]).is_none());
        assert!(temperature_tint([f64::NAN, 0.3]).is_none());
    }
}

/// Bradford's cone response matrix: XYZ → the sharpened cone space the
/// adaptation scales in.
pub(crate) const BRADFORD: hdr::Mat3 = [
    [0.8951, 0.2664, -0.1614],
    [-0.7502, 1.7135, 0.0367],
    [0.0389, -0.0685, 1.0296],
];

/// The Bradford adaptation from white `from` to white `to`, in XYZ.
pub(crate) fn bradford(from: [f64; 3], to: [f64; 3]) -> hdr::Mat3 {
    let m = BRADFORD;
    let cone = |w: [f64; 3]| {
        [
            m[0][0] * w[0] + m[0][1] * w[1] + m[0][2] * w[2],
            m[1][0] * w[0] + m[1][1] * w[1] + m[1][2] * w[2],
            m[2][0] * w[0] + m[2][1] * w[1] + m[2][2] * w[2],
        ]
    };
    let (s, d) = (cone(from), cone(to));
    let scale: hdr::Mat3 = [
        [d[0] / s[0], 0.0, 0.0],
        [0.0, d[1] / s[1], 0.0],
        [0.0, 0.0, d[2] / s[2]],
    ];
    hdr::mul(&hdr::invert(&m), &hdr::mul(&scale, &m))
}

/// The white-balance matrix in the RGB of `primaries`: adapt the white the
/// caller named to the reference white (6504 K, tint 0, on the same locus, so
/// that pair is exactly the identity).
fn white_balance_matrix(wb: &WhiteBalance, primaries: [[f64; 2]; 3]) -> [[f32; 3]; 3] {
    let from = white_xyz(wb.temperature_kelvin as f64, wb.tint as f64);
    let to = white_xyz(6504.0, 0.0);
    let rgb_to_xyz = hdr::rgb_to_xyz(primaries);
    let xyz_to_rgb = hdr::invert(&rgb_to_xyz);
    let m = hdr::mul(&xyz_to_rgb, &hdr::mul(&bradford(from, to), &rgb_to_xyz));
    let mut out = [[0f32; 3]; 3];
    for (i, row) in out.iter_mut().enumerate() {
        for (j, v) in row.iter_mut().enumerate() {
            *v = m[i][j] as f32;
        }
    }
    out
}

// ── Vibrance ─────────────────────────────────────────────────────────────────

/// A smooth bump over the orange hues: 1 at 30°, 0 at 5° and 55°.
#[inline]
fn skin_weight(h: f32) -> f32 {
    smoothstep(5.0, 30.0, h) * (1.0 - smoothstep(30.0, 55.0, h))
}

/// Pass 126: decided on the pixel's in-gamut colour (its HSV read needs
/// channels at or above 0), applied to the signed sample. A channel below 0
/// passes through, scaled about the pixel's own luma like the others, so
/// nothing is floored and a smoothed Vibrance agrees with this one.
fn apply_vibrance(px: &mut [f32], v: &Vibrance, ctx: &mut Ctx) {
    let (h, s, _) = rgb_to_hsv(&in_gamut(px));
    if s <= 0.0 {
        return;
    }
    let boost = v.amount * (1.0 - s) * (1.0 - v.skin_protection * skin_weight(h));
    let l = ctx.luma(px);
    scale_chroma(px, l, 1.0 + boost);
}

/// A pixel's channels with those below 0 at 0: what an HSV read is given
/// (Pass 126). The test is the old clamp's, so −0.0 stays as it was.
fn in_gamut(px: &[f32]) -> [f32; 3] {
    [0, 1, 2].map(|k| if px[k] < 0.0 { 0.0 } else { px[k] })
}

/// Pass 126b: a hue rotation (`hue(h, s)` the new hue) of the pixel's
/// in-gamut colour, through HSV as before; the part below 0 is added back
/// as it was. A rotation has no luminance gain, so the out-of-gamut part is
/// neither rotated nor scaled. A pixel with no negative channel is the old
/// clamp-then-rotate, bit for bit.
fn rotate_in_gamut(px: &mut [f32], hue: impl Fn(f32, f32) -> f32) {
    let seen = in_gamut(px);
    let (h, s, v) = rgb_to_hsv(&seen);
    let below = [0, 1, 2].map(|k| px[k] - seen[k]);
    hsv_to_rgb(hue(h, s), s, v, px);
    if below.iter().any(|b| *b < 0.0) {
        for k in 0..3 {
            px[k] += below[k];
        }
    }
}

// ── Curves ───────────────────────────────────────────────────────────────────

/// A monotone cubic (Fritsch–Carlson) interpolant through control points, flat
/// outside them.
pub(crate) struct Spline {
    pub(crate) xs: Vec<f32>,
    pub(crate) ys: Vec<f32>,
    /// Tangent at each control point.
    pub(crate) ms: Vec<f32>,
}

impl Spline {
    pub(crate) fn new(curve: &Curve) -> Spline {
        let xs: Vec<f32> = curve.points.iter().map(|p| p.x).collect();
        let ys: Vec<f32> = curve.points.iter().map(|p| p.y).collect();
        let n = xs.len();
        let deltas: Vec<f32> = (0..n - 1)
            .map(|k| (ys[k + 1] - ys[k]) / (xs[k + 1] - xs[k]))
            .collect();
        let mut ms = vec![0f32; n];
        ms[0] = deltas[0];
        ms[n - 1] = deltas[n - 2];
        for k in 1..n - 1 {
            ms[k] = if deltas[k - 1] * deltas[k] <= 0.0 {
                0.0
            } else {
                (deltas[k - 1] + deltas[k]) / 2.0
            };
        }
        for k in 0..n - 1 {
            if deltas[k] == 0.0 {
                ms[k] = 0.0;
                ms[k + 1] = 0.0;
                continue;
            }
            let a = ms[k] / deltas[k];
            let b = ms[k + 1] / deltas[k];
            let r = a * a + b * b;
            if r > 9.0 {
                let t = 3.0 / r.sqrt();
                ms[k] = t * a * deltas[k];
                ms[k + 1] = t * b * deltas[k];
            }
        }
        Spline { xs, ys, ms }
    }

    #[inline]
    pub(crate) fn eval(&self, x: f32) -> f32 {
        let n = self.xs.len();
        if x <= self.xs[0] {
            return self.ys[0];
        }
        if x >= self.xs[n - 1] {
            return self.ys[n - 1];
        }
        // The segment whose left point is the last x at or below `x`.
        let k = self.xs.partition_point(|&p| p <= x) - 1;
        let (x0, x1) = (self.xs[k], self.xs[k + 1]);
        let h = x1 - x0;
        let t = (x - x0) / h;
        let (t2, t3) = (t * t, t * t * t);
        let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
        let h10 = t3 - 2.0 * t2 + t;
        let h01 = -2.0 * t3 + 3.0 * t2;
        let h11 = t3 - t2;
        h00 * self.ys[k] + h10 * h * self.ms[k] + h01 * self.ys[k + 1] + h11 * h * self.ms[k + 1]
    }
}

/// The least luminance a refine divides by (Pass 98 C12).
const REFINE_FLOOR: f32 = 1e-6;

/// A tonal function `f` moved onto a three-channel pixel's luminance,
/// mixed with its per-channel application (`r` 1 per channel, 0 luminance
/// alone): `Curves::refine_saturation`'s form, and `LumaPrimary`'s (E78).
///
/// ```text
/// m_pc = f(v_c);  m_lr = f(0) + v_c × (f(y) − f(0)) / y  (y > 0, else m_pc)
/// v_c  = m_lr + r × (m_pc − m_lr)
/// ```
#[inline]
fn luminance_move(px: &mut [f32], f: impl Fn(f32) -> f32, r: f32, ctx: &mut Ctx) {
    let y = ctx.luma(px);
    let per_channel = [f(px[0]), f(px[1]), f(px[2])];
    if y > 0.0 {
        let f0 = f(0.0);
        // Held at 1e-6 (Pass 98 C12): `(f(y) − f0) / y` near 0⁺ is a slope,
        // which f32 loses into a huge ratio.
        if y < REFINE_FLOOR {
            ctx.clamped += 1;
        }
        let y = y.max(REFINE_FLOOR);
        let k = (f(y) - f0) / y;
        for (v, pc) in px.iter_mut().zip(per_channel) {
            let lr = f0 + *v * k;
            *v = lr + r * (pc - lr);
        }
    } else {
        px.copy_from_slice(&per_channel);
    }
}

/// E78: per channel at `mix` 0 (bit for bit `Primary`'s steps 2 and 3),
/// otherwise [`luminance_move`] with `r = 1 − mix`; one channel runs per
/// channel, where the two agree.
fn apply_luma_primary(px: &mut [f32], l: &LumaPrimary, ctx: &mut Ctx) {
    if px.len() == 3 && l.mix != 0.0 {
        luminance_move(px, |v| l.transfer(v), 1.0 - l.mix, ctx);
    } else {
        for v in px.iter_mut() {
            *v = l.transfer(*v);
        }
    }
}

/// E75: the per-channel gains that take the white of `gb` to 6504 K with no
/// tint, both at `Y = 1`, in the RGB of `primaries`; scaled so the
/// primaries' luminance row `L` gives `L · g = 1` when `hold_luminance` is
/// set. `None` when the stated white lies outside the primaries (a channel
/// at or below 1e-6 of its luminance), where a gain would be negative or
/// infinite.
pub(crate) fn gain_balance_gains(gb: &GainBalance, primaries: [[f64; 2]; 3]) -> Option<[f32; 3]> {
    let rgb_to_xyz = hdr::rgb_to_xyz(primaries);
    let xyz_to_rgb = hdr::invert(&rgb_to_xyz);
    let rgb = |xyz: [f64; 3]| -> [f64; 3] {
        [0, 1, 2].map(|i| {
            xyz_to_rgb[i][0] * xyz[0] + xyz_to_rgb[i][1] * xyz[1] + xyz_to_rgb[i][2] * xyz[2]
        })
    };
    let from = rgb(white_xyz(gb.temperature_kelvin as f64, gb.tint as f64));
    if from.iter().any(|&c| c.is_nan() || c <= 1e-6) {
        return None;
    }
    let to = rgb(white_xyz(6504.0, 0.0));
    let mut g = [0, 1, 2].map(|i| to[i] / from[i]);
    if gb.hold_luminance {
        let luma = rgb_to_xyz[1];
        let l = luma[0] * g[0] + luma[1] * g[1] + luma[2] * g[2];
        g = g.map(|v| v / l);
    }
    Some(g.map(|v| v as f32))
}

fn apply_curves(px: &mut [f32], c: &PlannedCurves, ctx: &mut Ctx) {
    if let Some(s) = &c.master {
        match c.refine {
            // Three channels: validation refuses a refine on grey.
            Some(r) if px.len() == 3 => luminance_move(px, |v| s.eval(v), r, ctx),
            _ => {
                for v in px.iter_mut() {
                    *v = s.eval(*v);
                }
            }
        }
    }
    if px.len() == 3 {
        for (i, s) in [&c.red, &c.green, &c.blue].into_iter().enumerate() {
            if let Some(s) = s {
                px[i] = s.eval(px[i]);
            }
        }
        if let Some(s) = &c.luma_vs_saturation {
            let l = ctx.luma(px);
            scale_chroma(px, l, s.eval(l));
        }
        // Pass 126b: decided on the in-gamut colour; the saturation curve
        // scales the signed sample about its own luma (as Vibrance does), the
        // hue curve rotates the in-gamut part only.
        // E71/E72 (0.21.0): one key, read once, for all four.
        if c.hue_vs_saturation.is_some()
            || c.saturation_vs_saturation.is_some()
            || c.hue_vs_hue.is_some()
            || c.hue_vs_luma.is_some()
        {
            let (h, sat, _) = rgb_to_hsv(&in_gamut(px));
            if sat > 0.0 {
                if let Some(s) = &c.hue_vs_saturation {
                    let l = ctx.luma(px);
                    scale_chroma(px, l, s.eval(h / 360.0));
                }
                if let Some(s) = &c.saturation_vs_saturation {
                    let l = ctx.luma(px);
                    scale_chroma(px, l, s.eval(sat));
                }
                if let Some(s) = &c.hue_vs_hue {
                    // Keyed by the captured hue, like the other three: the
                    // saturation curves above may have scaled chroma
                    // (negatively, flipping the hue 180°), and the shift
                    // is still the one at the pixel's own hue.
                    let shift = s.eval(h / 360.0);
                    rotate_in_gamut(px, |cur, _| cur + shift);
                }
                if let Some(s) = &c.hue_vs_luma {
                    let stops = s.eval(h / 360.0) * smoothstep(0.0, HSL_SATURATION_RAMP, sat);
                    if stops != 0.0 {
                        let g = stops.exp2();
                        for v in px.iter_mut() {
                            *v *= g;
                        }
                    }
                }
            }
        }
    }
}

// ── HSL bands ────────────────────────────────────────────────────────────────

pub(crate) const BAND_CENTRES: [f32; 8] = [0.0, 30.0, 60.0, 120.0, 180.0, 240.0, 275.0, 315.0];
const BAND_NAMES: [&str; 8] = [
    "red", "orange", "yellow", "green", "aqua", "blue", "purple", "magenta",
];

/// The adjustment at hue `h`: a periodic piecewise-linear blend of the two
/// nearest band centres.
#[inline]
fn band_adjust_at(h: f32, bands: &[BandAdjust; 8]) -> BandAdjust {
    let h = h.rem_euclid(360.0);
    let i = BAND_CENTRES.partition_point(|&c| c <= h).saturating_sub(1);
    let j = (i + 1) % 8;
    let c0 = BAND_CENTRES[i];
    let c1 = if j == 0 { 360.0 } else { BAND_CENTRES[j] };
    let t = ((h - c0) / (c1 - c0)).clamp(0.0, 1.0);
    let (a, b) = (bands[i], bands[j]);
    BandAdjust {
        hue: a.hue + (b.hue - a.hue) * t,
        saturation: a.saturation + (b.saturation - a.saturation) * t,
        luminance: a.luminance + (b.luminance - a.luminance) * t,
    }
}

/// Classic HSL's luminance, in stops per unit (Pass 94a): `v · 2^(k·L·w)`,
/// as PerceptualHsl's already is. Until 0.18.0 it was `v·(1 + L·w)`, which
/// at −1 takes a fully weighted colour to black (a pale-blue sky, Pass 92).
/// `k` = 1, picked 2026-10-07: k = 2's look was preferred but
/// its noise was not, and with the smoothing at k = 2 one synthetic cloud
/// bar missed by 1.3%; k = 1 smoothed was chosen by eye.
/// +1 is ×2.
pub const HSL_LUMINANCE_STOPS: f32 = 1.0;

/// Where an HSL band's weight reaches 1: `smoothstep(0, this, s)` of the
/// pixel's HSV saturation, so a neutral is never touched.
pub(crate) const HSL_SATURATION_RAMP: f32 = 0.25;

/// Pass 126: the band, its weight and its change are decided on the
/// pixel's in-gamut colour and applied to it in HSV, as before. The part
/// below 0 (`min(v_k, 0)`, which HSV cannot hold) is added back scaled by
/// the band's luminance gain: a hue or saturation change acts on the
/// in-gamut part and does not rotate the out-of-gamut part.
fn apply_hsl_bands(px: &mut [f32], bands: &[BandAdjust; 8], stops: f32) {
    let seen = in_gamut(px);
    let (h, s, v) = rgb_to_hsv(&seen);
    if s <= 0.0 {
        return;
    }
    let w = smoothstep(0.0, HSL_SATURATION_RAMP, s);
    let adj = band_adjust_at(h, bands);
    let gain = if adj.luminance == 0.0 {
        1.0
    } else {
        (stops * adj.luminance * w).exp2()
    };
    let below = [0, 1, 2].map(|k| px[k] - seen[k]);
    hsv_to_rgb(
        h + adj.hue * w,
        s * (1.0 + adj.saturation * w),
        v * gain,
        px,
    );
    if below.iter().any(|b| *b < 0.0) {
        for k in 0..3 {
            px[k] += gain * below[k];
        }
    }
}

fn describe_bands(bands: &[BandAdjust; 8]) -> String {
    let parts: Vec<String> = BAND_NAMES
        .iter()
        .zip(bands)
        .filter(|(_, b)| b.hue != 0.0 || b.saturation != 0.0 || b.luminance != 0.0)
        .map(|(n, b)| {
            format!(
                "{n} h{:+.0}° s{:+.2} l{:+.2}",
                b.hue, b.saturation, b.luminance
            )
        })
        .collect();
    if parts.is_empty() {
        "identity".to_string()
    } else {
        parts.join(", ")
    }
}

// ── Photoshop's tonal and colour ops ─────────────────────────────────────────

fn apply_levels(px: &mut [f32], l: &Levels, ctx: &mut Ctx) {
    let range = l.white - l.black;
    let inv_gamma = 1.0 / l.gamma;
    for v in px.iter_mut() {
        if *v < l.black || *v > l.white {
            ctx.clamped += 1;
        }
        let t = ((*v - l.black) / range).clamp(0.0, 1.0);
        *v = t.powf(inv_gamma);
    }
}

fn apply_threshold(px: &mut [f32], t: &Threshold, ctx: &Ctx) {
    let out = if ctx.luma(px) >= t.level { 1.0 } else { 0.0 };
    for v in px.iter_mut() {
        *v = out;
    }
}

fn apply_posterize(px: &mut [f32], p: &Posterize, ctx: &mut Ctx) {
    let levels = p.levels as f32;
    for v in px.iter_mut() {
        let clamped = v.clamp(0.0, 1.0);
        if clamped != *v {
            ctx.clamped += 1;
        }
        let k = (clamped * levels).floor().min(levels - 1.0);
        *v = k / (levels - 1.0);
    }
}

fn apply_gradient_map(px: &mut [f32], g: &GradientMap, ctx: &mut Ctx) {
    let l = ctx.luma(px);
    let clamped = l.clamp(0.0, 1.0);
    if clamped != l {
        ctx.clamped += 1;
    }
    let rgb = gradient_at(&g.stops, clamped);
    for (v, &x) in px.iter_mut().zip(&rgb) {
        *v = x;
    }
}

/// Photoshop's Selective Color family weights from a CMYK quadruple, as
/// stated on [`SelectiveColour`]: the nine families, index by
/// `ColourFamily::index`, sum to 1. The hue sector table (the ordering
/// of the cyan, magenta and yellow channels, ascending) is data here;
/// the achromatic split by `k` is the triangle under it.
fn selective_weights(cmyk: [f32; 4]) -> [f32; 9] {
    use crate::color::grade::ColourFamily as F;
    // (first, second) families by the ascending ordering of (c, m, y):
    // weight (1 − t) on the first, t on the second, t the middle channel
    // over the largest.
    const SECTORS: [(F, F); 6] = [
        (F::Yellows, F::Reds),   // c ≤ m ≤ y
        (F::Magentas, F::Reds),  // c ≤ y ≤ m
        (F::Yellows, F::Greens), // m ≤ c ≤ y
        (F::Greens, F::Cyans),   // m ≤ y ≤ c
        (F::Cyans, F::Blues),    // y ≤ c ≤ m
        (F::Blues, F::Magentas), // y ≤ m ≤ c
    ];
    const ORDERINGS: [[usize; 3]; 6] = [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ];
    let cmy = [cmyk[0], cmyk[1], cmyk[2]];
    let k = cmyk[3];
    let hue = cmy[0].max(cmy[1]).max(cmy[2]);
    let mut w = [0.0f32; 9];
    if hue > 0.0 {
        let mut order = [0usize, 1, 2];
        order.sort_by(|&a, &b| {
            cmy[a]
                .partial_cmp(&cmy[b])
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let row = ORDERINGS.iter().position(|o| *o == order).unwrap_or(0);
        let t = cmy[order[1]] / hue;
        let (a, b) = SECTORS[row];
        w[a.index()] += hue * (1.0 - t);
        w[b.index()] += hue * t;
    }
    let achro = 1.0 - hue;
    w[F::Whites.index()] += achro * (1.0 - 2.0 * k).max(0.0);
    w[F::Neutrals.index()] += achro * (1.0 - (2.0 * k - 1.0).abs());
    w[F::Blacks.index()] += achro * (2.0 * k - 1.0).max(0.0);
    w
}

fn apply_selective_color(px: &mut [f32], op: &SelectiveColour, ctx: &mut Ctx) {
    // A caller who planned without validating on one channel: the pixel
    // cannot be read as CMYK, so it is left (validate refuses it earlier).
    if px.len() != 3 {
        return;
    }
    let mut rgb = [0.0f32; 3];
    for (v, o) in px.iter().zip(&mut rgb) {
        *o = v.clamp(0.0, 1.0);
        if *o != *v {
            ctx.clamped += 1;
        }
    }
    let k = 1.0 - rgb[0].max(rgb[1]).max(rgb[2]);
    let cmyk = if k >= 1.0 {
        [0.0, 0.0, 0.0, 1.0]
    } else {
        let inv = 1.0 - k;
        [
            (1.0 - rgb[0] - k) / inv,
            (1.0 - rgb[1] - k) / inv,
            (1.0 - rgb[2] - k) / inv,
            k,
        ]
    };
    let w = selective_weights(cmyk);
    let mut out = cmyk;
    for adj in &op.adjustments {
        let weight = w[adj.colour.index()];
        if weight == 0.0 {
            continue;
        }
        for (channel, delta) in adj.deltas().iter().enumerate() {
            let scaled = if op.relative {
                weight * *delta * cmyk[channel]
            } else {
                weight * *delta
            };
            out[channel] += scaled;
        }
    }
    for o in &mut out {
        let clamped = o.clamp(0.0, 1.0);
        if clamped != *o {
            ctx.clamped += 1;
        }
        *o = clamped;
    }
    px[0] = (1.0 - out[0]) * (1.0 - out[3]);
    px[1] = (1.0 - out[1]) * (1.0 - out[3]);
    px[2] = (1.0 - out[2]) * (1.0 - out[3]);
}

/// One stop-to-stop interpolation of a gradient map at `l` (already in
/// `0..=1`): the piecewise-linear colour.
fn gradient_at(stops: &[crate::color::grade::GradientStop], l: f32) -> [f32; 3] {
    let colour = |s: &crate::color::grade::GradientStop| [s.colour.r, s.colour.g, s.colour.b];
    if l <= stops[0].position {
        return colour(&stops[0]);
    }
    for pair in stops.windows(2) {
        let (a, b) = (&pair[0], &pair[1]);
        if l <= b.position {
            let t = (l - a.position) / (b.position - a.position);
            let (ca, cb) = (colour(a), colour(b));
            return [
                ca[0] + t * (cb[0] - ca[0]),
                ca[1] + t * (cb[1] - ca[1]),
                ca[2] + t * (cb[2] - ca[2]),
            ];
        }
    }
    colour(&stops[stops.len() - 1])
}

// ── CDL ──────────────────────────────────────────────────────────────────────

fn apply_cdl(px: &mut [f32], c: &Cdl, ctx: &mut Ctx) {
    let slope = c.slope.as_array();
    let offset = c.offset.as_array();
    let power = c.power.as_array();
    for (i, v) in px.iter_mut().enumerate() {
        *v = *v * slope[i] + offset[i];
        if *v < 0.0 {
            *v = 0.0;
            ctx.clamped += 1;
        }
        if power[i] != 1.0 {
            *v = v.powf(power[i]);
        }
    }
    if px.len() == 3 && c.saturation != 1.0 {
        let l = BT709[0] * px[0] + BT709[1] * px[1] + BT709[2] * px[2];
        scale_chroma(px, l, c.saturation);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::grade::ClampedSamples;

    /// A qualifier as the run applies one: its key, then the correction
    /// through it.
    fn apply_qualifier_on(
        buf: &mut [f32],
        ch: usize,
        window: &Window,
        key: &HslKey,
        correction: &Primary,
        ctx: &mut Ctx,
        threads: usize,
    ) -> f32 {
        let keyed = qualifier_key(buf, ch, window, key, ctx, threads);
        apply_qualifier(buf, ch, &keyed, correction, ctx, threads)
    }

    /// Pass 116c: the GPU path reports each op it runs with the CPU's line.
    #[test]
    fn the_device_lines_are_the_cpus() {
        use crate::color::grade::{Blend, GradeLayer, GradeStage};
        let tone = |v: f32| Tone {
            highlights: v,
            shadows: -v,
            whites: v / 2.0,
            blacks: 0.0,
            smoothing: None,
            base: None,
        };
        let mut bands = HslBands {
            red: BandAdjust::IDENTITY,
            orange: BandAdjust::IDENTITY,
            yellow: BandAdjust::IDENTITY,
            green: BandAdjust::IDENTITY,
            aqua: BandAdjust::IDENTITY,
            blue: BandAdjust::IDENTITY,
            purple: BandAdjust::IDENTITY,
            magenta: BandAdjust::IDENTITY,
            smoothing: None,
        };
        let identity_bands = bands;
        bands.blue.saturation = -0.4;
        bands.orange.hue = 12.0;
        let ops = vec![
            GradeOp::Primary(primary(|p| {
                p.exposure = 0.5;
                p.hue_shift = 20.0;
            })),
            GradeOp::Primary(Primary::IDENTITY),
            GradeOp::Tone(tone(0.3)),
            GradeOp::Tone(tone(0.0)),
            GradeOp::HslBands(bands),
            GradeOp::HslBands(identity_bands),
        ];
        let grade = Grade {
            layers: vec![GradeLayer {
                name: "look".into(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: vec![GradeStage {
                    space: GradeSpace::LinearWorking,
                    ops,
                }],
            }],
        };
        let plan = plan(&grade, false, None, 2, 1, Cap::NONE).unwrap();
        let mut buf = vec![0.2, 0.4, 0.6, 0.9, 0.1, -0.05];
        let (report, _) = run(
            &mut buf,
            3,
            &Window::full(2, 1),
            &plan,
            1,
            None,
            Cancel::NONE,
        )
        .unwrap();
        let cpu = &report.layers[0].stages[0].ops;
        let device: Vec<String> = plan.layers[0].stages[0]
            .ops
            .iter()
            .map(|op| pointwise_line(op, 3, BT709).expect("a device line"))
            .collect();
        assert_eq!(&device, cpu);
    }
    use crate::color::grade::{CurvePoint, GradeLayer, GradeStage};

    fn ctx() -> Ctx {
        Ctx {
            luma: BT709,
            clamped: 0,
        }
    }

    fn primary(f: impl FnOnce(&mut Primary)) -> Primary {
        let mut p = Primary::IDENTITY;
        f(&mut p);
        p
    }

    fn primary_on(px: &mut [f32], p: &Primary, ctx: &mut Ctx) {
        apply_primary(px, p, 2f32.powf(p.exposure), ctx);
    }

    #[test]
    fn an_identity_primary_leaves_every_sample_bit_identical() {
        let mut ctx = ctx();
        for px in [[0.0, 0.0, 0.0], [0.2, 0.5, 0.9], [1.7, -0.1, 0.3]] {
            let mut out = px;
            primary_on(&mut out, &Primary::IDENTITY, &mut ctx);
            assert_eq!(out, px);
        }
        assert_eq!(ctx.clamped, 0, "the identity must not clamp anything");
    }

    #[test]
    fn exposure_of_one_stop_doubles_a_linear_sample() {
        let mut px = [0.25, 0.5, 0.1];
        primary_on(&mut px, &primary(|p| p.exposure = 1.0), &mut ctx());
        assert_eq!(px, [0.5, 1.0, 0.2]);
    }

    #[test]
    fn contrast_pivots_about_the_value_the_caller_named() {
        let p = primary(|p| {
            p.contrast = 2.0;
            p.contrast_pivot = 0.4;
        });
        let mut px = [0.4, 0.5, 0.3];
        primary_on(&mut px, &p, &mut ctx());
        assert!((px[0] - 0.4).abs() < 1e-6, "the pivot is fixed");
        assert!((px[1] - 0.6).abs() < 1e-6);
        assert!((px[2] - 0.2).abs() < 1e-6);
    }

    #[test]
    fn saturation_of_zero_leaves_only_luminance() {
        let mut px = [1.0, 0.0, 0.0];
        primary_on(&mut px, &primary(|p| p.saturation = 0.0), &mut ctx());
        assert!((px[0] - 0.2126).abs() < 1e-6);
        assert!((px[0] - px[1]).abs() < 1e-6 && (px[1] - px[2]).abs() < 1e-6);
    }

    #[test]
    fn a_hue_shift_of_three_hundred_and_sixty_degrees_is_the_identity() {
        let mut px = [0.3, 0.6, 0.2];
        primary_on(&mut px, &primary(|p| p.hue_shift = 360.0), &mut ctx());
        assert_eq!(px, [0.3, 0.6, 0.2]);
        let mut px = [0.3, 0.6, 0.2];
        primary_on(&mut px, &primary(|p| p.hue_shift = 120.0), &mut ctx());
        // 120° moves red → green → blue.
        assert!(
            (px[0] - 0.2).abs() < 1e-5 && (px[1] - 0.3).abs() < 1e-5 && (px[2] - 0.6).abs() < 1e-5,
            "{px:?}"
        );
    }

    #[test]
    fn the_operations_run_in_the_order_the_documentation_states() {
        // exposure (×2) then gain (×0.5) then contrast (×3 about 0) on 0.25:
        // (0.25 × 2 × 0.5 − 0) × 3 = 0.75. Any other order gives another number.
        let p = primary(|p| {
            p.exposure = 1.0;
            p.gain = Rgb {
                r: 0.5,
                g: 0.5,
                b: 0.5,
            };
            p.contrast = 3.0;
            p.contrast_pivot = 0.0;
        });
        let mut px = [0.25, 0.25, 0.25];
        primary_on(&mut px, &p, &mut ctx());
        assert!((px[0] - 0.75).abs() < 1e-6, "{px:?}");
    }

    fn key(hue: Option<KeyBand>, sat: Option<KeyBand>, luma: Option<KeyBand>) -> HslKey {
        HslKey {
            hue,
            saturation: sat,
            luma,
            blur_radius: 0,
            invert: false,
        }
    }

    #[test]
    fn a_qualifier_that_selects_nothing_leaves_the_image_alone() {
        let k = key(
            Some(KeyBand {
                centre: 200.0,
                width: 20.0,
                softness: 10.0,
            }),
            None,
            None,
        );
        let mut buf = vec![1.0, 0.0, 0.0, 0.9, 0.1, 0.1];
        let before = buf.clone();
        let cov = apply_qualifier_on(
            &mut buf,
            3,
            &Window::full(2, 1),
            &k,
            &primary(|p| p.exposure = 2.0),
            &mut ctx(),
            1,
        );
        assert_eq!(cov, 0.0);
        assert_eq!(buf, before);
    }

    #[test]
    fn a_qualifier_band_ramps_smoothly_rather_than_stepping() {
        let band = KeyBand {
            centre: 0.5,
            width: 0.2,
            softness: 0.2,
        };
        let mut last = 1.0;
        let mut max_step: f32 = 0.0;
        for i in 0..=100 {
            let d = i as f32 / 100.0 * 0.4;
            let w = band_weight(d, &band);
            assert!(w <= last + 1e-6, "weight must fall monotonically");
            max_step = max_step.max(last - w);
            last = w;
        }
        assert_eq!(band_weight(0.1, &band), 1.0);
        assert_eq!(band_weight(0.3, &band), 0.0);
        assert!(max_step < 0.05, "largest step {max_step}");
        assert!(
            (band_weight(0.2, &band) - 0.5).abs() < 1e-6,
            "smoothstep midpoint"
        );
    }

    #[test]
    fn a_hue_key_wraps_across_red() {
        let k = key(
            Some(KeyBand {
                centre: 350.0,
                width: 40.0,
                softness: 0.0,
            }),
            None,
            None,
        );
        // Hue 5° is 15° from 350° across the wrap: inside the band.
        let (h, _, _) = rgb_to_hsv(&[1.0, 0.083, 0.0]);
        assert!((h - 5.0).abs() < 0.5, "{h}");
        assert_eq!(key_weight(&[1.0, 0.083, 0.0], &k, &ctx()), 1.0);
        // 60° is 70° away: outside.
        assert_eq!(key_weight(&[1.0, 1.0, 0.0], &k, &ctx()), 0.0);
    }

    #[test]
    fn a_neutral_pixel_is_never_selected_by_a_hue_key() {
        let hue = Some(KeyBand {
            centre: 0.0,
            width: 360.0,
            softness: 0.0,
        });
        assert_eq!(
            key_weight(&[0.5, 0.5, 0.5], &key(hue, None, None), &ctx()),
            0.0
        );
        // …but a luma-only key selects it like any other pixel.
        let luma = Some(KeyBand {
            centre: 0.5,
            width: 0.2,
            softness: 0.0,
        });
        assert_eq!(
            key_weight(&[0.5, 0.5, 0.5], &key(None, None, luma), &ctx()),
            1.0
        );
    }

    #[test]
    fn inverting_a_mask_and_correcting_is_the_complement_of_not_inverting() {
        let luma = Some(KeyBand {
            centre: 0.2,
            width: 0.2,
            softness: 0.0,
        });
        let src = vec![0.2, 0.2, 0.2, 0.8, 0.8, 0.8];
        let corr = primary(|p| p.exposure = 1.0);
        let mut a = src.clone();
        apply_qualifier_on(
            &mut a,
            3,
            &Window::full(2, 1),
            &key(None, None, luma),
            &corr,
            &mut ctx(),
            1,
        );
        let mut inv = key(None, None, luma);
        inv.invert = true;
        let mut b = src.clone();
        apply_qualifier_on(&mut b, 3, &Window::full(2, 1), &inv, &corr, &mut ctx(), 1);
        assert_eq!(&a[..3], &[0.4, 0.4, 0.4], "dark pixel doubled");
        assert_eq!(&a[3..], &[0.8, 0.8, 0.8], "bright pixel untouched");
        assert_eq!(&b[..3], &[0.2, 0.2, 0.2]);
        assert_eq!(&b[3..], &[1.6, 1.6, 1.6]);
    }

    #[test]
    fn white_balance_at_the_reference_white_is_the_identity() {
        // The op is skipped there, so a sample is bit-identical (covered for
        // every identity by `every_identity_operation_leaves_every_sample_bit_identical`);
        // the matrix itself is the identity only to its arithmetic.
        let m = white_balance_matrix(
            &WhiteBalance {
                temperature_kelvin: 6504.0,
                tint: 0.0,
            },
            hdr::primaries_of_code(9).unwrap(),
        );
        for (i, row) in m.iter().enumerate() {
            for (j, v) in row.iter().enumerate() {
                let want = if i == j { 1.0 } else { 0.0 };
                assert!((v - want).abs() < 1e-5, "{m:?}");
            }
        }
    }

    #[test]
    fn a_lower_temperature_cools_and_a_higher_one_warms() {
        let prim = hdr::primaries_of_code(1).unwrap();
        let cool = white_balance_matrix(
            &WhiteBalance {
                temperature_kelvin: 4000.0,
                tint: 0.0,
            },
            prim,
        );
        let warm = white_balance_matrix(
            &WhiteBalance {
                temperature_kelvin: 9000.0,
                tint: 0.0,
            },
            prim,
        );
        let apply = |m: [[f32; 3]; 3]| {
            let g = [1.0f32, 1.0, 1.0];
            [
                m[0][0] * g[0] + m[0][1] * g[1] + m[0][2] * g[2],
                m[1][0] * g[0] + m[1][1] * g[1] + m[1][2] * g[2],
                m[2][0] * g[0] + m[2][1] * g[1] + m[2][2] * g[2],
            ]
        };
        let c = apply(cool);
        let w = apply(warm);
        assert!(c[2] > c[0], "4000 K should push grey toward blue: {c:?}");
        assert!(w[0] > w[2], "9000 K should push grey toward red: {w:?}");
        // A full adaptation between those whites is a large move, but never a
        // sign flip or an order of magnitude.
        for v in c.iter().chain(w.iter()) {
            assert!(*v > 0.4 && *v < 2.5, "{c:?} {w:?}");
        }
    }

    #[test]
    fn positive_tint_is_magenta_and_negative_is_green() {
        let prim = hdr::primaries_of_code(1).unwrap();
        let mag = white_balance_matrix(
            &WhiteBalance {
                temperature_kelvin: 6504.0,
                tint: 0.03,
            },
            prim,
        );
        let g_after = mag[1][0] + mag[1][1] + mag[1][2];
        let r_after = mag[0][0] + mag[0][1] + mag[0][2];
        assert!(
            g_after < r_after,
            "magenta tint lowers green relative to red: {mag:?}"
        );
        let green = white_balance_matrix(
            &WhiteBalance {
                temperature_kelvin: 6504.0,
                tint: -0.03,
            },
            prim,
        );
        assert!(green[1][0] + green[1][1] + green[1][2] > green[0][0] + green[0][1] + green[0][2]);
    }

    #[test]
    fn tone_bands_lift_shadows_and_pull_highlights_where_they_say() {
        let t = Tone {
            highlights: -1.0,
            shadows: 1.0,
            whites: 0.0,
            blacks: 0.0,
            smoothing: None,
            base: None,
        };
        let mut dark = [0.1, 0.1, 0.1];
        let mut mid = [0.5, 0.5, 0.5];
        let mut bright = [0.95, 0.95, 0.95];
        apply_tone(&mut dark, &t, &ctx());
        apply_tone(&mut mid, &t, &ctx());
        apply_tone(&mut bright, &t, &ctx());
        assert!(dark[0] > 0.1 && dark[0] < 0.4, "{dark:?}");
        assert!(bright[0] < 0.95 && bright[0] > 0.6, "{bright:?}");
        assert!(
            (mid[0] - 0.5).abs() < 0.1,
            "the midtones barely move: {mid:?}"
        );
        let identity = Tone {
            highlights: 0.0,
            shadows: 0.0,
            whites: 0.0,
            blacks: 0.0,
            smoothing: None,
            base: None,
        };
        let mut px = [0.3, 0.6, 0.2];
        apply_tone(&mut px, &identity, &ctx());
        assert_eq!(px, [0.3, 0.6, 0.2]);
        // Bit-exact at zero delta: -0.0 + 0 would come back +0.0.
        let mut neg_zero = [-0.0f32; 3];
        apply_tone(&mut neg_zero, &identity, &ctx());
        assert_eq!(neg_zero.map(f32::to_bits), [(-0.0f32).to_bits(); 3]);
    }

    /// The four ops against their stated formulas, worked in `f64` here.
    #[test]
    fn tone_white_balance_vibrance_and_hsl_bands_are_their_stated_formulas() {
        let step = |a: f64, b: f64, x: f64| {
            let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let close = |got: [f32; 3], want: [f64; 3], tol: f64, what: &str| {
            for (g, w) in got.iter().zip(want) {
                assert!(
                    (f64::from(*g) - w).abs() < tol,
                    "{what}: {got:?} vs {want:?}"
                );
            }
        };

        // Tone, at lumas inside every ramp (a grey's luma is itself).
        let t = Tone {
            highlights: -0.8,
            shadows: 0.6,
            whites: 0.4,
            blacks: -0.3,
            smoothing: None,
            base: None,
        };
        for l in [0.05, 0.2, 0.4, 0.6, 0.8, 0.95, 1.5] {
            let delta = 0.25 * (0.6 * (1.0 - step(0.15, 0.65, l)) - 0.8 * step(0.35, 0.85, l))
                + 0.15 * (-0.3 * (1.0 - step(0.0, 0.30, l)) + 0.4 * step(0.70, 1.0, l));
            let mut px = [l as f32; 3];
            apply_tone(&mut px, &t, &ctx());
            close(px, [l + delta; 3], 1e-6, "tone");
        }

        // White balance: light of the named illuminant comes out neutral.
        // CIE's published daylight whites, and a tint as a step of Δuv
        // along the daylight locus's normal.
        let srgb = [
            [3.2404542, -1.5371385, -0.4985314],
            [-0.9692660, 1.8760108, 0.0415560],
            [0.0556434, -0.2040259, 1.0572252],
        ];
        let rgb_of = |x: f64, y: f64| {
            let xyz = [x / y, 1.0, (1.0 - x - y) / y];
            srgb.map(|r: [f64; 3]| r[0] * xyz[0] + r[1] * xyz[1] + r[2] * xyz[2])
        };
        let uv_6504 = |k: f64| {
            let x = 0.244063 + 0.09911e3 / k + 2.9678e6 / (k * k) - 4.6070e9 / (k * k * k);
            let y = -3.0 * x * x + 2.87 * x - 0.275;
            let d = -2.0 * x + 12.0 * y + 3.0;
            [4.0 * x / d, 6.0 * y / d]
        };
        let tinted = |tint: f64| {
            let (a, b, at) = (uv_6504(6503.0), uv_6504(6505.0), uv_6504(6504.0));
            let t = [b[0] - a[0], b[1] - a[1]];
            let len = t[0].hypot(t[1]);
            let mut n = [-t[1] / len, t[0] / len];
            if n[1] < 0.0 {
                n = [-n[0], -n[1]];
            }
            let uv = [at[0] + tint * n[0], at[1] + tint * n[1]];
            let d = 2.0 * uv[0] - 8.0 * uv[1] + 4.0;
            (3.0 * uv[0] / d, 2.0 * uv[1] / d)
        };
        let (gx, gy) = tinted(0.02);
        let (mx, my) = tinted(-0.02);
        for (kelvin, tint, x, y) in [
            (5003.0, 0.0, 0.34567, 0.35850),
            (7504.0, 0.0, 0.29902, 0.31485),
            (6504.0, 0.02, gx, gy),
            (6504.0, -0.02, mx, my),
        ] {
            let m = white_balance_matrix(
                &WhiteBalance {
                    temperature_kelvin: kelvin,
                    tint,
                },
                hdr::primaries_of_code(1).unwrap(),
            );
            let p = rgb_of(x, y).map(|v| v as f32);
            let got = m.map(|r| r[0] * p[0] + r[1] * p[1] + r[2] * p[2]);
            close(got, [1.0; 3], 2e-3, "white balance");
        }

        // Vibrance: hue 30 is skin, 17.5 half of it, 210 none.
        for (px, w_skin) in [
            ([0.6f64, 0.45, 0.3], 1.0),
            ([0.6, 0.3875, 0.3], step(5.0, 30.0, 17.5)),
            ([0.3, 0.45, 0.6], 0.0),
        ] {
            let v = Vibrance {
                amount: 0.8,
                skin_protection: 0.5,
                smoothing: None,
            };
            let l = 0.2126 * px[0] + 0.7152 * px[1] + 0.0722 * px[2];
            let s = 0.5;
            let boost = 0.8 * (1.0 - s) * (1.0 - 0.5 * w_skin);
            let mut got = px.map(|c| c as f32);
            apply_vibrance(&mut got, &v, &mut ctx());
            close(
                got,
                px.map(|c| l + (c - l) * (1.0 + boost)),
                1e-6,
                "vibrance",
            );
        }

        // HslBands: HSV (15°, 0.6, 0.5), halfway between red and orange.
        let mut bands = [BandAdjust::IDENTITY; 8];
        bands[0] = BandAdjust {
            hue: 10.0,
            saturation: 0.2,
            luminance: 0.4,
        };
        bands[1] = BandAdjust {
            hue: 30.0,
            saturation: -0.6,
            luminance: 0.0,
        };
        let (h, s) = (15.0 + 20.0, 0.6 * (1.0 - 0.2));
        let v = 0.5 * (f64::from(HSL_LUMINANCE_STOPS) * 0.2).exp2();
        let (c, m) = (v * s, v - v * s);
        let mut got = [0.5, 0.275, 0.2];
        apply_hsl_bands(&mut got, &bands, HSL_LUMINANCE_STOPS);
        close(got, [v, m + c * h / 60.0, m], 1e-5, "hsl bands");
    }

    #[test]
    fn a_qualifier_blend_keeps_an_unchanged_samples_bits() {
        // Saturation 0 on a grey pixel changes nothing numerically; at a
        // partial key weight the blend must not turn -0.0 into +0.0
        // (`x + m·0`), as the layer/group composites already hold.
        let mut buf = vec![-0.0f32; 3];
        let correction = primary(|p| p.saturation = 0.0);
        apply_qualifier(&mut buf, 3, &[0.5], &correction, &mut ctx(), 1);
        assert_eq!(
            buf.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            vec![(-0.0f32).to_bits(); 3]
        );
    }

    #[test]
    fn vibrance_boosts_a_pastel_more_than_a_saturated_colour_and_spares_skin() {
        let v = Vibrance {
            amount: 1.0,
            skin_protection: 1.0,
            smoothing: None,
        };
        let mut pastel = [0.6, 0.5, 0.5];
        let mut vivid = [1.0, 0.0, 0.0];
        let (_, s_pastel_before, _) = rgb_to_hsv(&pastel);
        apply_vibrance(&mut pastel, &v, &mut ctx());
        apply_vibrance(&mut vivid, &v, &mut ctx());
        let (_, s_pastel, _) = rgb_to_hsv(&pastel);
        assert!(
            s_pastel > s_pastel_before * 1.5,
            "pastel {s_pastel_before} → {s_pastel}"
        );
        assert_eq!(vivid, [1.0, 0.0, 0.0], "fully saturated gets nothing");
        // Skin: hue 30°, medium saturation. Protected fully.
        let mut skin = [0.8, 0.6, 0.4];
        let (h, _, _) = rgb_to_hsv(&skin);
        assert!((h - 30.0).abs() < 1.0);
        let before = skin;
        apply_vibrance(&mut skin, &v, &mut ctx());
        assert_eq!(skin, before);
    }

    /// Vibrance and HslBands before Pass 126: the pixel clamped at 0
    /// first. Kept to hold that a pixel with no negative channel is
    /// untouched by the pass.
    fn vibrance_before_126(px: &mut [f32], v: &Vibrance) {
        for c in px.iter_mut() {
            if *c < 0.0 {
                *c = 0.0;
            }
        }
        let (h, s, _) = rgb_to_hsv(px);
        if s <= 0.0 {
            return;
        }
        let boost = v.amount * (1.0 - s) * (1.0 - v.skin_protection * skin_weight(h));
        let l = ctx().luma(px);
        scale_chroma(px, l, 1.0 + boost);
    }

    fn hsl_bands_before_126(px: &mut [f32], bands: &[BandAdjust; 8], stops: f32) {
        for c in px.iter_mut() {
            if *c < 0.0 {
                *c = 0.0;
            }
        }
        let (h, s, v) = rgb_to_hsv(px);
        if s <= 0.0 {
            return;
        }
        let w = smoothstep(0.0, HSL_SATURATION_RAMP, s);
        let adj = band_adjust_at(h, bands);
        let gain = if adj.luminance == 0.0 {
            1.0
        } else {
            (stops * adj.luminance * w).exp2()
        };
        hsv_to_rgb(
            h + adj.hue * w,
            s * (1.0 + adj.saturation * w),
            v * gain,
            px,
        );
    }

    fn test_bands() -> [BandAdjust; 8] {
        let mut bands = [BandAdjust::IDENTITY; 8];
        bands[4].saturation = 0.2; // aqua
        bands[5].luminance = -1.0; // blue
        bands[5].hue = 30.0;
        bands[1].saturation = 0.3; // orange
        bands
    }

    /// Pass 126: a pixel with no negative channel gets the bytes it got
    /// before the clamps went, in both ops.
    #[test]
    fn vibrance_and_hsl_bands_keep_their_bytes_without_a_negative() {
        let v = Vibrance {
            amount: 0.6,
            skin_protection: 0.7,
            smoothing: None,
        };
        let bands = test_bands();
        for i in 0..4096u32 {
            let px: [f32; 3] = [0, 1, 2].map(|k| {
                let x = (i * 3 + k).wrapping_mul(0x9E37_79B9).rotate_left(7) as f32;
                1.2 * x / u32::MAX as f32
            });
            let (mut a, mut b) = (px, px);
            apply_vibrance(&mut a, &v, &mut ctx());
            vibrance_before_126(&mut b, &v);
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "vibrance {px:?}");
            let (mut a, mut b) = (px, px);
            apply_hsl_bands(&mut a, &bands, HSL_LUMINANCE_STOPS);
            hsl_bands_before_126(&mut b, &bands, HSL_LUMINANCE_STOPS);
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "hsl {px:?}");
        }
    }

    /// Pass 126: a channel below 0 passes through both ops (nothing is
    /// floored); the decision — the skin weight, the band, its weight — is
    /// the in-gamut colour's; the output is finite and moves continuously
    /// as the channel crosses 0.
    #[test]
    fn vibrance_and_hsl_bands_pass_a_negative_channel_through() {
        let v = Vibrance {
            amount: 0.6,
            skin_protection: 0.7,
            smoothing: None,
        };
        let bands = test_bands();
        // Out of gamut: an orange (skin-ish hue), a blue, an aqua; and a
        // lone −0.0005 like Vibrance's own output on the repro.
        let pixels = [
            [0.8, 0.55, -0.05],
            [-0.08, 0.15, 0.7],
            [-0.1, 0.5, 0.45],
            [0.3, 0.2, -0.0005],
        ];
        for px in pixels {
            let seen = in_gamut(&px);
            // Vibrance: the in-gamut colour's boost, about the signed luma.
            let mut out = px;
            apply_vibrance(&mut out, &v, &mut ctx());
            let (h, s, _) = rgb_to_hsv(&seen);
            let boost = v.amount * (1.0 - s) * (1.0 - v.skin_protection * skin_weight(h));
            let mut want = px;
            scale_chroma(&mut want, ctx().luma(&px), 1.0 + boost);
            assert_eq!(out, want, "vibrance {px:?}");
            // HslBands: the in-gamut colour's result, plus the part below 0
            // scaled by the band's luminance gain.
            let mut out = px;
            apply_hsl_bands(&mut out, &bands, HSL_LUMINANCE_STOPS);
            let mut r = seen;
            hsl_bands_before_126(&mut r, &bands, HSL_LUMINANCE_STOPS);
            let (h, s, _) = rgb_to_hsv(&seen);
            let w = smoothstep(0.0, HSL_SATURATION_RAMP, s);
            let adj = band_adjust_at(h, &bands);
            let gain = (HSL_LUMINANCE_STOPS * adj.luminance * w).exp2();
            for k in 0..3 {
                assert!(out[k].is_finite());
                let below = px[k].min(0.0);
                assert!(
                    (out[k] - (r[k] + gain * below)).abs() <= 1e-6,
                    "hsl {px:?} {k}"
                );
                if px[k] < 0.0 {
                    assert!(out[k] < r[k], "hsl {px:?}: channel {k} was floored");
                }
            }
            // Continuity: the negative channel at −1e-6 against 0.
            for k in (0..3).filter(|k| px[*k] < 0.0) {
                let (mut near, mut zero) = (px, px);
                near[k] = -1e-6;
                zero[k] = 0.0;
                let (mut a, mut b) = (near, zero);
                apply_vibrance(&mut a, &v, &mut ctx());
                apply_vibrance(&mut b, &v, &mut ctx());
                let (mut c, mut d) = (near, zero);
                apply_hsl_bands(&mut c, &bands, HSL_LUMINANCE_STOPS);
                apply_hsl_bands(&mut d, &bands, HSL_LUMINANCE_STOPS);
                for j in 0..3 {
                    assert!((a[j] - b[j]).abs() <= 1e-5, "vibrance at 0: {px:?}");
                    assert!((c[j] - d[j]).abs() <= 1e-5, "hsl at 0: {px:?}");
                }
            }
        }
    }

    /// The hue steps and Primary's gamma before Pass 126b: the pixel
    /// clamped at 0 first. Kept to hold that a pixel with no negative
    /// channel is untouched by the pass.
    fn floor(px: &mut [f32]) {
        for c in px.iter_mut() {
            if *c < 0.0 {
                *c = 0.0;
            }
        }
    }

    fn hue_shift_before_126b(px: &mut [f32], shift: f32) {
        floor(px);
        let (h, s, v) = rgb_to_hsv(px);
        hsv_to_rgb(h + shift, s, v, px);
    }

    fn hue_curves_before_126b(px: &mut [f32], c: &PlannedCurves) {
        floor(px);
        let (h, sat, _) = rgb_to_hsv(px);
        if sat > 0.0 {
            if let Some(s) = &c.hue_vs_saturation {
                let l = ctx().luma(px);
                scale_chroma(px, l, s.eval(h / 360.0));
            }
            if let Some(s) = &c.hue_vs_hue {
                // Keyed by the captured hue (E71's one-key rule), not the
                // hue the saturation scale left behind.
                floor(px);
                let (h2, sat, v) = rgb_to_hsv(px);
                hsv_to_rgb(h2 + s.eval(h / 360.0), sat, v, px);
            }
        }
    }

    /// Curves with only the two hue curves: saturation 0.6…0.9 (≤ 1, so it
    /// makes no negative of its own) and a hue offset −20…+25°.
    fn hue_curves() -> PlannedCurves {
        let pts = |ys: [f32; 4]| Curve {
            points: (0..4)
                .map(|i| CurvePoint {
                    x: i as f32 / 3.0,
                    y: ys[i],
                })
                .collect(),
        };
        plan_curves(&Curves {
            master: None,
            red: None,
            green: None,
            blue: None,
            luma_vs_saturation: None,
            hue_vs_saturation: Some(pts([0.9, 0.6, 0.8, 0.9])),
            hue_vs_hue: Some(pts([10.0, -20.0, 25.0, 10.0])),
            hue_vs_luma: None,
            saturation_vs_saturation: None,
            refine_saturation: None,
        })
    }

    fn gamma_primary() -> Primary {
        primary(|p| {
            p.gamma = Rgb {
                r: 1.4,
                g: 0.8,
                b: 2.2,
            }
        })
    }

    /// Pass 126b: a pixel with no negative channel gets the bytes it got
    /// before, through Primary's hue shift, its gamma and both hue curves.
    #[test]
    fn hue_steps_and_gamma_keep_their_bytes_without_a_negative() {
        let curves = hue_curves();
        for i in 0..4096u32 {
            let px: [f32; 3] = [0, 1, 2].map(|k| {
                let x = (i * 3 + k).wrapping_mul(0x9E37_79B9).rotate_left(11) as f32;
                1.3 * x / u32::MAX as f32
            });
            let (mut a, mut b) = (px, px);
            primary_on(&mut a, &primary(|p| p.hue_shift = 37.0), &mut ctx());
            hue_shift_before_126b(&mut b, 37.0);
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "hue shift {px:?}");
            let (mut a, mut b) = (px, px);
            primary_on(&mut a, &gamma_primary(), &mut ctx());
            for (v, g) in b.iter_mut().zip([1.4f32, 0.8, 2.2]) {
                *v = v.max(0.0).powf(1.0 / g);
            }
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "gamma {px:?}");
            let (mut a, mut b) = (px, px);
            apply_curves(&mut a, &curves, &mut ctx());
            hue_curves_before_126b(&mut b, &curves);
            assert_eq!(a.map(f32::to_bits), b.map(f32::to_bits), "curves {px:?}");
        }
    }

    /// Pass 126b: a channel below 0 passes every hue step and the gamma:
    /// the hue is decided and rotated on the in-gamut colour, the part below
    /// 0 is added back as it was (a rotation has no gain), the gamma is the
    /// identity below 0; nothing is counted, and the output moves
    /// continuously as the channel crosses 0.
    #[test]
    fn hue_steps_and_gamma_pass_a_negative_channel_through() {
        let curves = hue_curves();
        let pixels = [
            [0.8, 0.55, -0.05],
            [-0.08, 0.15, 0.7],
            [-0.1, 0.5, 0.45],
            [0.3, 0.2, -0.0005],
            [-0.2, -0.1, 0.4],
        ];
        for px in pixels {
            let seen = in_gamut(&px);
            let below = [0, 1, 2].map(|k| px[k] - seen[k]);
            let mut c = ctx();
            // The hue shift: the old result on the in-gamut colour, plus below.
            let mut out = px;
            primary_on(&mut out, &primary(|p| p.hue_shift = 37.0), &mut c);
            let mut r = seen;
            hue_shift_before_126b(&mut r, 37.0);
            assert_eq!(out, [0, 1, 2].map(|k| r[k] + below[k]), "hue shift {px:?}");
            // The gamma: the identity below 0.
            let mut out = px;
            primary_on(&mut out, &gamma_primary(), &mut c);
            for k in (0..3).filter(|k| px[*k] < 0.0) {
                assert_eq!(out[k], px[k], "gamma {px:?} {k}");
            }
            // The curves: the saturation scales the signed sample about its
            // luma, then the in-gamut part of that rotates.
            let mut out = px;
            apply_curves(&mut out, &curves, &mut c);
            let (h, _, _) = rgb_to_hsv(&seen);
            let mut want = px;
            let l = ctx().luma(&want);
            scale_chroma(
                &mut want,
                l,
                curves.hue_vs_saturation.as_ref().unwrap().eval(h / 360.0),
            );
            let s = curves.hue_vs_hue.as_ref().unwrap();
            let mid = in_gamut(&want);
            let mid_below = [0, 1, 2].map(|k| want[k] - mid[k]);
            let mut r = mid;
            let (h2, s2, v2) = rgb_to_hsv(&mid);
            hsv_to_rgb(h2 + s.eval(h / 360.0), s2, v2, &mut r);
            for k in 0..3 {
                assert!(
                    (out[k] - (r[k] + mid_below[k])).abs() <= 1e-6,
                    "curves {px:?} {k}"
                );
                assert!(out[k].is_finite());
            }
            assert_eq!(c.clamped, 0, "nothing counted: {px:?}");
            // Continuity: each negative channel at −1e-6 against 0.
            for k in (0..3).filter(|k| px[*k] < 0.0) {
                let (mut near, mut zero) = (px, px);
                near[k] = -1e-6;
                zero[k] = 0.0;
                // Each step on its own (the gamma's power is steep at 0+ by
                // itself, which is not this pass's).
                for step in 0..3 {
                    let run = |mut p: [f32; 3]| {
                        match step {
                            0 => primary_on(&mut p, &primary(|q| q.hue_shift = 37.0), &mut ctx()),
                            1 => primary_on(&mut p, &gamma_primary(), &mut ctx()),
                            _ => apply_curves(&mut p, &curves, &mut ctx()),
                        }
                        p
                    };
                    let (a, b) = (run(near), run(zero));
                    for j in 0..3 {
                        assert!(
                            (a[j] - b[j]).abs() <= 1e-5,
                            "step {step} at 0: {px:?} {a:?} {b:?}"
                        );
                    }
                }
            }
        }
    }

    /// Pass 126b, the per-step reading: a negative made inside the op
    /// before its hue step (here Primary's saturation 1.6 on a saturated,
    /// non-negative colour) now passes the hue shift unrotated, where it was
    /// clamped before. The bytes change only where the hue step's input has
    /// a negative channel.
    #[test]
    fn a_negative_made_inside_primary_passes_its_hue_shift() {
        let p = primary(|p| {
            p.saturation = 1.6;
            p.hue_shift = 20.0;
        });
        let only_sat = primary(|p| p.saturation = 1.6);
        for px in [[0.9f32, 0.2, 0.1], [0.4, 0.45, 0.42]] {
            let mut mid = px;
            primary_on(&mut mid, &only_sat, &mut ctx());
            let mut out = px;
            primary_on(&mut out, &p, &mut ctx());
            let mut before = mid;
            hue_shift_before_126b(&mut before, 20.0);
            if mid.iter().any(|v| *v < 0.0) {
                let seen = in_gamut(&mid);
                assert_eq!(
                    out,
                    [0, 1, 2].map(|k| before[k] + (mid[k] - seen[k])),
                    "{px:?}"
                );
            } else {
                assert_eq!(out.map(f32::to_bits), before.map(f32::to_bits), "{px:?}");
            }
        }
    }

    #[test]
    fn a_monotone_curve_never_overshoots_its_control_points() {
        let s = Spline::new(&Curve {
            points: vec![
                CurvePoint { x: 0.0, y: 0.0 },
                CurvePoint { x: 0.1, y: 0.05 },
                CurvePoint { x: 0.2, y: 0.9 },
                CurvePoint { x: 1.0, y: 1.0 },
            ],
        });
        let mut last = -1.0;
        for i in 0..=1000 {
            let x = i as f32 / 1000.0;
            let y = s.eval(x);
            assert!(y >= last - 1e-6, "not monotone at {x}: {last} → {y}");
            assert!((0.0..=1.0).contains(&y), "overshoot at {x}: {y}");
            last = y;
        }
        assert_eq!(s.eval(0.2), 0.9, "hits its control points");
        assert_eq!(s.eval(-1.0), 0.0, "flat below");
        assert_eq!(s.eval(2.0), 1.0, "flat above");
    }

    #[test]
    fn an_identity_curve_is_the_identity_everywhere() {
        let s = Spline::new(&Curve {
            points: vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 1.0 }],
        });
        for i in 0..=100 {
            let x = i as f32 / 100.0;
            assert!((s.eval(x) - x).abs() < 1e-6);
        }
    }

    #[test]
    fn hsl_bands_blend_linearly_between_their_centres_and_wrap() {
        let mut bands = [BandAdjust::IDENTITY; 8];
        bands[0].hue = 10.0; // red
        bands[1].hue = 30.0; // orange
        assert_eq!(band_adjust_at(0.0, &bands).hue, 10.0);
        assert_eq!(band_adjust_at(30.0, &bands).hue, 30.0);
        assert!((band_adjust_at(15.0, &bands).hue - 20.0).abs() < 1e-5);
        // Between magenta (315°) and red (360°/0°): halfway is 337.5°.
        assert!((band_adjust_at(337.5, &bands).hue - 5.0).abs() < 1e-5);
        // A neutral pixel is never touched.
        let mut grey = [0.4, 0.4, 0.4];
        apply_hsl_bands(&mut grey, &bands, HSL_LUMINANCE_STOPS);
        assert_eq!(grey, [0.4, 0.4, 0.4]);
    }

    #[test]
    fn a_cdl_follows_the_asc_formula() {
        let c = Cdl {
            slope: Rgb {
                r: 2.0,
                g: 1.0,
                b: 1.0,
            },
            offset: Rgb {
                r: 0.1,
                g: 0.0,
                b: -1.0,
            },
            power: Rgb {
                r: 1.0,
                g: 2.0,
                b: 1.0,
            },
            saturation: 1.0,
        };
        let mut ctx = ctx();
        let mut px = [0.2, 0.5, 0.3];
        apply_cdl(&mut px, &c, &mut ctx);
        assert!((px[0] - 0.5).abs() < 1e-6);
        assert!((px[1] - 0.25).abs() < 1e-6);
        assert_eq!(px[2], 0.0, "clamped before the power");
        assert_eq!(ctx.clamped, 1);
    }

    fn master(points: &[(f32, f32)]) -> GradeOp {
        GradeOp::Curves(Curves {
            master: Some(Curve {
                points: points.iter().map(|&(x, y)| CurvePoint { x, y }).collect(),
            }),
            red: None,
            green: None,
            blue: None,
            luma_vs_saturation: None,
            hue_vs_saturation: None,
            hue_vs_hue: None,
            hue_vs_luma: None,
            saturation_vs_saturation: None,
            refine_saturation: None,
        })
    }

    fn encoded(space: ColourSpaceRef) -> GradeSpace {
        GradeSpace::Encoded {
            space,
            intent: crate::color::RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
        }
    }

    #[test]
    fn curve_points_above_one_only_where_values_can_exceed_one() {
        let headroom = HdrScale {
            white_nits: 203.0,
            peak_nits: 1000.0,
            effects_peak_nits: 1000.0,
        };
        let no_headroom = HdrScale {
            white_nits: 1000.0,
            peak_nits: 1000.0,
            effects_peak_nits: 1000.0,
        };
        let high = master(&[(0.0, 0.0), (1.0, 1.0), (4.0, 2.0)]);
        let in_stage = |space: GradeSpace| {
            one_layer(vec![GradeStage {
                space,
                ops: vec![high.clone()],
            }])
        };
        let field_of = |r: Result<GradePlan, PixlError>| match r {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            Err(other) => panic!("{other:?}"),
            Ok(_) => "ok".to_string(),
        };
        // Linear stages carry values above 1 by design, SDR or HDR.
        let linear = in_stage(GradeSpace::LinearWorking);
        linear.validate(None).unwrap();
        assert_eq!(
            field_of(plan(&linear, false, None, 2, 1, crate::limits::Cap::NONE)),
            "ok"
        );
        let linear_srgb = in_stage(encoded(ColourSpaceRef::LinearSrgb));
        assert_eq!(
            field_of(plan(
                &linear_srgb,
                false,
                None,
                2,
                1,
                crate::limits::Cap::NONE
            )),
            "ok"
        );
        // An sRGB stage: only inside an HDR pipeline with headroom.
        let srgb = in_stage(encoded(ColourSpaceRef::Srgb));
        srgb.validate(None).unwrap();
        assert_eq!(
            field_of(plan(&srgb, false, None, 2, 1, crate::limits::Cap::NONE)),
            "grade.layers[0].stages[0].ops[0].master.points[2].x"
        );
        assert_eq!(
            field_of(plan(
                &srgb,
                false,
                Some(headroom),
                2,
                1,
                crate::limits::Cap::NONE
            )),
            "ok"
        );
        assert_eq!(
            field_of(plan(
                &srgb,
                false,
                Some(no_headroom),
                2,
                1,
                crate::limits::Cap::NONE
            )),
            "grade.layers[0].stages[0].ops[0].master.points[2].x",
            "a tone map's white is its peak: nothing sits above 1"
        );
        // A PQ stage is a signal in 0..=1.
        let pq = in_stage(encoded(ColourSpaceRef::Rec2100Pq));
        assert_eq!(
            field_of(plan(
                &pq,
                false,
                Some(headroom),
                2,
                1,
                crate::limits::Cap::NONE
            )),
            "grade.layers[0].stages[0].ops[0].master.points[2].x"
        );
        // A hue curve never leaves 0..=1, and nothing goes below 0.
        let mut hue = Curves {
            master: None,
            red: None,
            green: None,
            blue: None,
            luma_vs_saturation: None,
            hue_vs_saturation: None,
            hue_vs_hue: Some(Curve {
                points: vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.2, y: 0.0 }],
            }),
            hue_vs_luma: None,
            saturation_vs_saturation: None,
            refine_saturation: None,
        };
        let hue_grade = |c: &Curves| {
            one_layer(vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![GradeOp::Curves(c.clone())],
            }])
        };
        assert!(matches!(
            hue_grade(&hue).validate(None),
            Err(PixlError::InvalidRequest { field, .. })
                if field == "grade.layers[0].stages[0].ops[0].hue_vs_hue.points[1].x"
        ));
        hue.hue_vs_hue = None;
        hue.master = Some(Curve {
            points: vec![
                CurvePoint { x: -0.5, y: 0.0 },
                CurvePoint { x: 1.0, y: 1.0 },
            ],
        });
        assert!(matches!(
            hue_grade(&hue).validate(None),
            Err(PixlError::InvalidRequest { field, .. })
                if field == "grade.layers[0].stages[0].ops[0].master.points[0].x"
        ));
    }

    #[test]
    fn a_curve_past_one_is_monotone_continuous_and_hits_its_points() {
        let s = Spline::new(&Curve {
            points: vec![
                CurvePoint { x: 0.0, y: 0.0 },
                CurvePoint { x: 0.5, y: 0.4 },
                CurvePoint { x: 1.0, y: 1.0 },
                CurvePoint { x: 4.0, y: 2.0 },
            ],
        });
        let mut last = s.eval(0.0);
        for i in 1..=40_000 {
            let x = i as f32 / 10_000.0;
            let y = s.eval(x);
            assert!(y >= last, "not monotone at {x}: {last} → {y}");
            assert!(y - last < 1e-3, "a step at {x}: {last} → {y}");
            last = y;
        }
        assert_eq!(s.eval(1.0), 1.0);
        assert_eq!(s.eval(4.0), 2.0);
        assert_eq!(s.eval(9.0), 2.0, "flat past the last point");
    }

    #[test]
    fn display_range_blends_are_refused_in_linear_light_and_read_the_tone_scale_above_hdr_white() {
        let with_blend = |mode: BlendMode, space: GradeSpace| Grade {
            layers: vec![GradeLayer {
                name: String::new(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend { mode, space },
                stages: vec![GradeStage {
                    space: GradeSpace::LinearWorking,
                    ops: vec![GradeOp::Primary(Primary::IDENTITY)],
                }],
            }],
        };
        for linear in [
            GradeSpace::LinearWorking,
            encoded(ColourSpaceRef::LinearSrgb),
            encoded(ColourSpaceRef::LinearDisplayP3),
        ] {
            assert!(matches!(
                with_blend(BlendMode::Screen, linear.clone()).validate(None),
                Err(PixlError::Unsupported { operation, .. })
                    if operation == "blend mode in a scene-linear space"
            ));
            with_blend(BlendMode::Multiply, linear)
                .validate(None)
                .unwrap();
        }
        let headroom = Some(HdrScale {
            white_nits: 203.0,
            peak_nits: 1000.0,
            effects_peak_nits: 1000.0,
        });
        let srgb = with_blend(BlendMode::Overlay, encoded(ColourSpaceRef::Srgb));
        srgb.validate(None).unwrap();
        assert!(plan(&srgb, false, None, 2, 1, crate::limits::Cap::NONE).is_ok());
        // Above HDR white (Pass 77): each channel's linear light in the
        // space's primaries, on PQ's scale to the effects' peak.
        assert!(plan(&srgb, false, headroom, 2, 1, crate::limits::Cap::NONE).is_ok());
        let pq = with_blend(BlendMode::Overlay, encoded(ColourSpaceRef::Rec2100Pq));
        assert!(plan(&pq, false, headroom, 2, 1, crate::limits::Cap::NONE).is_ok());
        // A profile that names no primaries has nothing to read them in.
        let p3 = cms::icc_bytes(&cms::profile_for(&ColourSpaceRef::DisplayP3).unwrap()).unwrap();
        let icc = with_blend(BlendMode::Overlay, encoded(ColourSpaceRef::Icc(p3)));
        assert!(plan(&icc, false, None, 2, 1, crate::limits::Cap::NONE).is_ok());
        assert!(matches!(
            plan(&icc, false, headroom, 2, 1, crate::limits::Cap::NONE),
            Err(PixlError::Unsupported { operation, .. })
                if operation == "blend mode above display white"
        ));
    }

    #[test]
    fn a_display_range_blend_above_hdr_white_is_its_formula_on_the_tone_scale() {
        let headroom = HdrScale {
            white_nits: 203.0,
            peak_nits: 10_000.0,
            effects_peak_nits: 1000.0,
        };
        let tones = headroom.tones().unwrap();
        // White sits at 0.77 of the scale, 1% of white at 0.25.
        assert!(
            (tones.tone(1.0) - 0.7723).abs() < 1e-3,
            "{}",
            tones.tone(1.0)
        );
        assert!((tones.tone(0.01) - 0.2514).abs() < 1e-3);
        assert_eq!(tones.tone(10.0), 1.0);
        for mode in [
            BlendMode::Screen,
            BlendMode::Overlay,
            BlendMode::HardLight,
            BlendMode::SoftLight,
        ] {
            let plan = plan_blend(
                &Blend {
                    mode,
                    space: encoded(ColourSpaceRef::DisplayP3),
                },
                "blend",
                false,
                Some(headroom),
            )
            .unwrap();
            assert!(
                plan.description.contains("1000 cd/m²"),
                "{}",
                plan.description
            );
            // A dim colour under a highlight above white, and a pixel past
            // the scale's top: in P3's primaries its red is above the top
            // and its green below 0, both clamped and counted. Stated in
            // Rec.2020's primaries and moved into the working space.
            let working = |mut v: Vec<f32>| {
                hdr::apply_matrix(&mut v, &pixlrgb::from_rec2020());
                v
            };
            let input = working(vec![0.02f32, 0.05, 0.01, 0.6, 0.6, 0.6, 9.0, 0.3, 0.1]);
            let layer = working(vec![2.0f32, 1.5, 1.2, 0.3, 0.9, 0.1, 0.5, 0.5, 0.5]);
            let mut result = layer.clone();
            let clamped =
                composite(&mut result, &input, 3, &plan, 1.0, None, 2, (3, 3, 0, 0)).unwrap();
            assert_eq!(clamped, 2, "{mode:?}");
            // The reference: into P3's linear primaries, each channel on the
            // scale, the formula, and back.
            let into = pixlrgb::into_primaries(hdr::primaries_of_code(12).unwrap());
            let out_of = hdr::invert(&into);
            let m = |m: &hdr::Mat3, v: &[f32]| -> [f64; 3] {
                [0, 1, 2].map(|r| (0..3).map(|c| m[r][c] * v[c] as f64).sum())
            };
            for k in 0..3 {
                let (a, b) = (
                    m(&into, &input[k * 3..k * 3 + 3]),
                    m(&into, &layer[k * 3..k * 3 + 3]),
                );
                let blended: Vec<f32> = (0..3)
                    .map(|c| {
                        let x = tones.of(a[c] as f32).clamp(0.0, 1.0);
                        let y = tones.of(b[c] as f32).clamp(0.0, 1.0);
                        tones.back(mode.apply(x, y))
                    })
                    .collect();
                let want = m(&out_of, &blended);
                for c in 0..3 {
                    let got = result[k * 3 + c] as f64;
                    assert!(
                        (got - want[c]).abs() < 1e-4 * want[c].abs().max(1.0),
                        "{mode:?} pixel {k}: {got} against {}",
                        want[c]
                    );
                }
            }
        }
    }

    /// Every operation at its identity, alone, inside a half-covering masked
    /// group, and in a masked layer at half opacity: each leaves every sample
    /// — negatives, `−0.0`, subnormal-scale values and highlights above 1
    /// included — bit-identical, clamps nothing, at any thread count.
    #[test]
    fn every_identity_operation_leaves_every_sample_bit_identical() {
        use crate::color::grade::{
            BandAdjust, Blend, ColourGrade, Dehaze, Grain, HslBands, KeyBand, LocalContrast,
            Sharpen, Vibrance, Vignette, Wheel,
        };
        use crate::color::mask::{
            Contour, Feather, FillRule, Mask, MaskComponent, MaskMode, MaskShape, Point, Polygon,
        };

        const SPECIALS: [f32; 8] = [-0.3, -0.0, 0.0, 1e-8, 0.18, 0.5, 1.0, 4.0];
        let (w, h) = (32u32, 16u32);
        let source: Vec<f32> = (0..(w * h) as usize)
            .flat_map(|i| {
                [
                    SPECIALS[i % 8],
                    SPECIALS[(i / 8) % 8],
                    SPECIALS[(i / 64) % 8],
                ]
            })
            .collect();

        let flat = |y: f32| Curve {
            points: vec![
                CurvePoint { x: 0.0, y },
                CurvePoint { x: 0.4, y },
                CurvePoint { x: 1.0, y },
            ],
        };
        let no_curves = Curves {
            master: None,
            red: None,
            green: None,
            blue: None,
            luma_vs_saturation: None,
            hue_vs_saturation: None,
            hue_vs_hue: None,
            hue_vs_luma: None,
            saturation_vs_saturation: None,
            refine_saturation: None,
        };
        let point = |x: f32, y: f32| crate::color::mask::Point { x, y };
        let ops = vec![
            GradeOp::Primary(Primary::IDENTITY),
            GradeOp::Primary(primary(|p| p.hue_shift = 360.0)),
            GradeOp::Tone(Tone {
                highlights: 0.0,
                shadows: 0.0,
                whites: 0.0,
                blacks: 0.0,
                smoothing: None,
                base: None,
            }),
            GradeOp::WhiteBalance(WhiteBalance {
                temperature_kelvin: 6504.0,
                tint: 0.0,
            }),
            GradeOp::Vibrance(Vibrance {
                amount: 0.0,
                skin_protection: 0.7,
                smoothing: None,
            }),
            GradeOp::Curves(Curves {
                luma_vs_saturation: Some(flat(1.0)),
                hue_vs_saturation: Some(flat(1.0)),
                hue_vs_hue: Some(flat(0.0)),
                hue_vs_luma: None,
                saturation_vs_saturation: None,
                ..no_curves.clone()
            }),
            GradeOp::Curves(Curves {
                hue_vs_hue: Some(flat(0.0)),
                hue_vs_luma: None,
                saturation_vs_saturation: None,
                ..no_curves.clone()
            }),
            // 0.21.0 (E71, E72): flat at their identities, dropped.
            GradeOp::Curves(Curves {
                hue_vs_luma: Some(flat(0.0)),
                saturation_vs_saturation: Some(flat(1.0)),
                ..no_curves.clone()
            }),
            // E78 at any mix, E75 at the reference white (held or not).
            GradeOp::LumaPrimary(LumaPrimary {
                lift: 0.0,
                gamma: 1.0,
                gain: 1.0,
                mix: 0.5,
            }),
            GradeOp::GainBalance(GainBalance {
                temperature_kelvin: 6504.0,
                tint: 0.0,
                hold_luminance: true,
            }),
            GradeOp::HslBands(HslBands {
                red: BandAdjust::IDENTITY,
                orange: BandAdjust::IDENTITY,
                yellow: BandAdjust::IDENTITY,
                green: BandAdjust::IDENTITY,
                aqua: BandAdjust::IDENTITY,
                blue: BandAdjust::IDENTITY,
                purple: BandAdjust::IDENTITY,
                magenta: BandAdjust::IDENTITY,
                smoothing: None,
            }),
            GradeOp::Cdl(Cdl {
                slope: Rgb::ONE,
                offset: Rgb::ZERO,
                power: Rgb::ONE,
                saturation: 1.0,
            }),
            GradeOp::Lut {
                // A LUT that would swap red and blue, at no strength.
                lut: LutRef::Cube(
                    "LUT_3D_SIZE 2\n0 0 0\n0 0 1\n0 1 0\n0 1 1\n1 0 0\n1 0 1\n1 1 0\n1 1 1\n"
                        .to_string(),
                ),
                amount: 0.0,
                out_of_domain: OutOfDomain::Clamp,
            },
            GradeOp::Qualifier {
                key: HslKey {
                    hue: Some(KeyBand {
                        centre: 120.0,
                        width: 90.0,
                        softness: 30.0,
                    }),
                    saturation: None,
                    luma: None,
                    blur_radius: 2,
                    invert: false,
                },
                correction: Primary::IDENTITY,
                smoothing: None,
            },
            GradeOp::ChannelMixer(ChannelMixer::IDENTITY),
            GradeOp::AddColour(crate::color::grade::AddColour {
                colour: Rgb {
                    r: 0.2,
                    g: 0.1,
                    b: 0.05,
                },
                space: ColourSpaceRef::Srgb,
                amount: 0.0,
            }),
            GradeOp::AddColour(crate::color::grade::AddColour {
                colour: Rgb::ZERO,
                space: ColourSpaceRef::LinearSrgb,
                amount: 3.0,
            }),
            GradeOp::Defringe(Defringe {
                purple: crate::color::grade::FringeBand {
                    hue: KeyBand {
                        centre: 290.0,
                        width: 60.0,
                        softness: 20.0,
                    },
                    amount: 0.0,
                },
                green: crate::color::grade::FringeBand {
                    hue: KeyBand {
                        centre: 115.0,
                        width: 60.0,
                        softness: 20.0,
                    },
                    amount: 0.0,
                },
                edges: crate::color::mask::EdgeKey {
                    sigma: 0.01,
                    low: 0.05,
                    high: 0.15,
                },
            }),
            GradeOp::ColourGrade(ColourGrade {
                shadows: Wheel::IDENTITY,
                midtones: Wheel::IDENTITY,
                highlights: Wheel::IDENTITY,
                global: Wheel::IDENTITY,
                blending: 0.5,
                balance: 0.3,
                smoothing: None,
            }),
            GradeOp::Sharpen(Sharpen {
                amount: 0.0,
                radius: 1.0,
                detail: 0.5,
                masking: 0.2,
            }),
            GradeOp::LocalContrast(LocalContrast {
                amount: 0.0,
                radius: 0.05,
                midtones: 0.5,
            }),
            GradeOp::Dehaze(Dehaze {
                amount: 0.0,
                radius: 0.02,
                smoothing: None,
            }),
            GradeOp::Vignette(Vignette {
                amount: 0.0,
                midpoint: 0.3,
                roundness: 0.0,
                feather: 0.5,
                style: VignetteStyle::Exposure { highlights: 0.5 },
                centre: point(0.5, 0.5),
                half_size: point(0.5, 0.5),
                rotation_degrees: 0.0,
            }),
            GradeOp::Grain(Grain {
                amount: 0.0,
                size: 0.01,
                roughness: 0.5,
                seed: 7,
                response: crate::color::grade::GrainResponse::Midtones,
                chroma: crate::color::grade::ChromaGrain::NONE,
            }),
            GradeOp::ParametricCurve(ParametricCurve {
                shadows: 0.0,
                darks: 0.0,
                lights: 0.0,
                highlights: 0.0,
                splits: crate::color::grade::CurveSplits {
                    low: 0.25,
                    mid: 0.5,
                    high: 0.75,
                },
                reach: CurveReach::HalfGap,
            }),
            GradeOp::ParametricCurve(ParametricCurve {
                shadows: 0.0,
                darks: 0.0,
                lights: 0.0,
                highlights: 0.0,
                splits: crate::color::grade::CurveSplits {
                    low: 0.25,
                    mid: 0.5,
                    high: 0.75,
                },
                reach: CurveReach::Range(0.25),
            }),
        ];
        let half = Mask {
            components: vec![MaskComponent {
                shape: MaskShape::Polygon(Polygon {
                    contours: vec![Contour {
                        points: vec![
                            Point { x: 0.1, y: 0.0 },
                            Point { x: 0.6, y: 0.0 },
                            Point { x: 0.6, y: 1.0 },
                            Point { x: 0.1, y: 1.0 },
                        ],
                    }],
                    fill_rule: FillRule::NonZero,
                }),
                mode: MaskMode::Add,
                opacity: 1.0,
                invert: false,
                feather: Feather {
                    radius: 0.2,
                    edge: crate::color::mask::FeatherEdge::Zero,
                },
                refine: None,
                smooth: 0.0,
                contrast: 0.0,
                shift: 0.0,
            }],
            edge: None,
            invert: false,
            space: None,
        };
        let layer = |ops: Vec<GradeOp>, mask: Option<Mask>, opacity: f32| GradeLayer {
            name: String::new(),
            enabled: true,
            opacity,
            mask,
            blend: Blend::NORMAL,
            stages: vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops,
            }],
        };

        for op in &ops {
            let grades = [
                ("alone", layer(vec![op.clone()], None, 1.0)),
                (
                    "in a masked group",
                    layer(
                        vec![GradeOp::Masked {
                            mask: half.clone(),
                            opacity: 0.5,
                            ops: vec![op.clone()],
                        }],
                        None,
                        1.0,
                    ),
                ),
                (
                    "in a masked layer at half opacity",
                    layer(vec![op.clone()], Some(half.clone()), 0.5),
                ),
            ];
            for (how, l) in grades {
                let grade = Grade { layers: vec![l] };
                // A parametric curve is refused in a linear stage, which is
                // the only stage whose way in and out is itself bit-exact;
                // its executor is what this checks, so it is planned there.
                if !matches!(op, GradeOp::ParametricCurve(_)) {
                    grade
                        .validate(None)
                        .unwrap_or_else(|e| panic!("{op:?} {how} is not a valid request: {e}"));
                }
                let plan = plan(&grade, false, None, w, h, crate::limits::Cap::NONE).unwrap();
                for threads in [1, 7] {
                    let mut buf = source.clone();
                    let (report, _) = run(
                        &mut buf,
                        3,
                        &Window::full(w, h),
                        &plan,
                        threads,
                        None,
                        Cancel::NONE,
                    )
                    .unwrap();
                    for (i, (a, b)) in buf.iter().zip(&source).enumerate() {
                        assert_eq!(
                            a.to_bits(),
                            b.to_bits(),
                            "{op:?} {how} at {threads} threads moved sample {i}: {b} → {a}"
                        );
                    }
                    assert_eq!(
                        report.clamped_samples,
                        ClampedSamples::Counted(0),
                        "{op:?} {how} clamped at identity"
                    );
                }
            }
        }
    }

    fn parametric(a: [f32; 4], splits: (f32, f32, f32)) -> ParametricCurve {
        ParametricCurve {
            shadows: a[0],
            darks: a[1],
            lights: a[2],
            highlights: a[3],
            splits: crate::color::grade::CurveSplits {
                low: splits.0,
                mid: splits.1,
                high: splits.2,
            },
            reach: CurveReach::HalfGap,
        }
    }

    #[test]
    fn a_parametric_curve_is_monotone_at_every_extreme() {
        let extremes = [-1.0f32, 0.0, 1.0];
        for splits in [
            (0.25, 0.5, 0.75),
            (0.1, 0.2, 0.9),
            (0.05, 0.5, 0.95),
            (0.6, 0.7, 0.8),
        ] {
            for i in 0..81usize {
                let a = [
                    extremes[i % 3],
                    extremes[i / 3 % 3],
                    extremes[i / 9 % 3],
                    extremes[i / 27 % 3],
                ];
                let op = parametric(a, splits);
                let points = op.points();
                let spline = Spline::new(&Curve {
                    points: points.clone(),
                });
                assert_eq!(spline.eval(0.0), 0.0);
                assert_eq!(spline.eval(1.0), 1.0);
                for p in &points {
                    assert_eq!(spline.eval(p.x), p.y, "{a:?} {splits:?}: misses its point");
                }
                // Monotone to within the `f32` evaluation, as every spline
                // here is: a flat segment's two Hermite weights can round
                // to an ulp over its level (see
                // `a_monotone_curve_never_overshoots_its_control_points`).
                let mut last = 0.0f32;
                for k in 0..=4000 {
                    let y = spline.eval(k as f32 / 4000.0);
                    assert!(
                        y >= last - 1e-6,
                        "{a:?} {splits:?}: not monotone at {k}: {last} → {y}; points {points:?}"
                    );
                    last = y;
                }
            }
        }
        // Through the op: a value outside 0..=1 is left where it is.
        let op = parametric([0.5, -0.3, 0.4, -0.8], (0.25, 0.5, 0.75));
        let grade = one_layer(vec![GradeStage {
            space: encoded(ColourSpaceRef::Srgb),
            ops: vec![GradeOp::ParametricCurve(op)],
        }]);
        grade.validate(None).unwrap();
        let curve_plan = plan(&grade, false, None, 3, 1, crate::limits::Cap::NONE).unwrap();
        // Neutral pixels, so leaving sRGB (a matrix) cannot mix a moved
        // channel into an unmoved one: all below 0, all above 1, in range.
        let mut buf = vec![-0.2f32, -0.2, -0.2, 1.7, 1.7, 1.7, 0.3, 0.3, 0.3];
        // Entering sRGB and leaving it moves values by rounding; compare the
        // out-of-range ones to where they came back to with no curve at all.
        let identity = one_layer(vec![GradeStage {
            space: encoded(ColourSpaceRef::Srgb),
            ops: vec![GradeOp::Primary(primary(|p| p.exposure = 0.0))],
        }]);
        let mut reference = buf.clone();
        let identity_plan = plan(&identity, false, None, 3, 1, crate::limits::Cap::NONE).unwrap();
        run(
            &mut reference,
            3,
            &Window::full(3, 1),
            &identity_plan,
            1,
            None,
            Cancel::NONE,
        )
        .unwrap();
        run(
            &mut buf,
            3,
            &Window::full(3, 1),
            &curve_plan,
            1,
            None,
            Cancel::NONE,
        )
        .unwrap();
        assert_eq!(
            bits(&buf[..6]),
            bits(&reference[..6]),
            "outside 0..=1 is left alone"
        );
        assert_ne!(buf[6], reference[6], "inside, the curve moves it");
        // Refused where the values are linear light.
        let linear = one_layer(vec![GradeStage {
            space: GradeSpace::LinearWorking,
            ops: vec![GradeOp::ParametricCurve(op)],
        }]);
        assert!(matches!(
            linear.validate(None),
            Err(PixlError::Unsupported { operation, .. }) if operation == "display-referred operation in linear light"
        ));
        // And the splits must be in order, strictly inside 0..1.
        let bad = one_layer(vec![GradeStage {
            space: encoded(ColourSpaceRef::Srgb),
            ops: vec![GradeOp::ParametricCurve(parametric(
                [0.0; 4],
                (0.5, 0.5, 0.75),
            ))],
        }]);
        assert!(matches!(
            bad.validate(None),
            Err(PixlError::InvalidRequest { field, .. }) if field.ends_with(".splits")
        ));
    }

    #[test]
    fn refine_saturation_mixes_per_channel_with_the_luminance_move() {
        let s_curve = Curve {
            points: vec![
                CurvePoint { x: 0.0, y: 0.05 },
                CurvePoint { x: 0.3, y: 0.2 },
                CurvePoint { x: 0.7, y: 0.85 },
                CurvePoint { x: 1.0, y: 1.0 },
            ],
        };
        let curves = |refine: Option<f32>| {
            plan_curves(&Curves {
                master: Some(s_curve.clone()),
                red: None,
                green: None,
                blue: None,
                luma_vs_saturation: None,
                hue_vs_saturation: None,
                hue_vs_hue: None,
                hue_vs_luma: None,
                saturation_vs_saturation: None,
                refine_saturation: refine,
            })
        };
        let pixels = [
            [0.6f32, 0.3, 0.2],
            [0.1, 0.4, 0.8],
            [0.5, 0.5, 0.5],
            [0.0, 0.0, 0.0],
        ];
        let run_with = |refine: Option<f32>, px: [f32; 3]| {
            let mut out = px;
            apply_curves(&mut out, &curves(refine), &mut ctx());
            out
        };
        for px in pixels {
            // 1 is today's master curve, bit for bit.
            assert_eq!(
                bits3(run_with(Some(1.0), px)),
                bits3(run_with(None, px)),
                "{px:?}"
            );
            let f = Spline::new(&s_curve);
            let lr = run_with(Some(0.0), px);
            let y = ctx().luma(&px);
            if y > 0.0 {
                // 0 keeps each channel's offset from f(0) in the pixel's own
                // proportions: hue and saturation, around the curve's black.
                let f0 = f.eval(0.0);
                for c in 0..3 {
                    let want = f0 + px[c] * (f.eval(y) - f0) / y;
                    assert!((lr[c] - want).abs() < 1e-6, "{px:?}: {lr:?}");
                }
            } else {
                assert_eq!(lr, run_with(None, px), "black keeps the per-channel curve");
            }
            // In between, a straight mix.
            let half = run_with(Some(0.5), px);
            let full = run_with(None, px);
            for c in 0..3 {
                assert!((half[c] - (lr[c] + 0.5 * (full[c] - lr[c]))).abs() < 1e-6);
            }
        }
        // A neutral stays neutral either way.
        let grey = run_with(Some(0.0), [0.5, 0.5, 0.5]);
        assert!((grey[0] - grey[1]).abs() < 1e-6 && (grey[1] - grey[2]).abs() < 1e-6);
    }

    fn bits3(v: [f32; 3]) -> [u32; 3] {
        v.map(f32::to_bits)
    }

    fn bits(v: &[f32]) -> Vec<u32> {
        v.iter().map(|f| f.to_bits()).collect()
    }

    #[test]
    fn refine_saturation_is_refused_by_name_where_it_means_nothing() {
        let with = |master: bool, refine: f32| {
            one_layer(vec![GradeStage {
                space: encoded(ColourSpaceRef::Srgb),
                ops: vec![GradeOp::Curves(Curves {
                    master: master.then(|| Curve {
                        points: vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                    }),
                    red: (!master).then(|| Curve {
                        points: vec![CurvePoint { x: 0.0, y: 0.0 }, CurvePoint { x: 1.0, y: 1.0 }],
                    }),
                    green: None,
                    blue: None,
                    luma_vs_saturation: None,
                    hue_vs_saturation: None,
                    hue_vs_hue: None,
                    hue_vs_luma: None,
                    saturation_vs_saturation: None,
                    refine_saturation: Some(refine),
                })],
            }])
        };
        let field = |g: Grade, channels: Option<u8>| match g.validate(channels) {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("{other:?}"),
        };
        let at = "grade.layers[0].stages[0].ops[0].refine_saturation";
        assert_eq!(field(with(false, 0.5), None), at, "no master curve");
        assert_eq!(field(with(true, 1.5), None), at, "out of range");
        let mut grey = with(true, 0.5);
        grey.layers[0].stages[0].space = GradeSpace::LinearWorking;
        assert_eq!(field(grey, Some(1)), at, "grey");
        with(true, 0.5).validate(None).unwrap();
    }

    #[test]
    fn a_paint_overlay_is_refused_where_white_is_not_one() {
        use crate::color::grade::Vignette;
        use crate::color::mask::Point;
        let paint = |space: GradeSpace| {
            one_layer(vec![GradeStage {
                space,
                ops: vec![GradeOp::Vignette(Vignette {
                    amount: -0.5,
                    midpoint: 0.3,
                    roundness: 0.0,
                    feather: 0.4,
                    style: VignetteStyle::PaintOverlay,
                    centre: Point { x: 0.5, y: 0.5 },
                    half_size: Point { x: 0.5, y: 0.5 },
                    rotation_degrees: 0.0,
                })],
            }])
        };
        assert!(matches!(
            paint(GradeSpace::LinearWorking).validate(None),
            Err(PixlError::Unsupported { .. })
        ));
        let srgb = paint(encoded(ColourSpaceRef::Srgb));
        srgb.validate(None).unwrap();
        assert!(plan(&srgb, false, None, 4, 4, crate::limits::Cap::NONE).is_ok());
        let headroom = HdrScale {
            white_nits: 203.0,
            peak_nits: 1000.0,
            effects_peak_nits: 1000.0,
        };
        assert!(matches!(
            plan(&srgb, false, Some(headroom), 4, 4, crate::limits::Cap::NONE),
            Err(PixlError::Unsupported { operation, .. }) if operation == "display-referred operation above display white"
        ));
    }

    /// A grade of one plain layer over the whole frame: what every test here
    /// that is not about layers wants.
    fn one_layer(stages: Vec<GradeStage>) -> Grade {
        Grade {
            layers: vec![GradeLayer {
                name: String::new(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages,
            }],
        }
    }

    #[test]
    fn the_linear_working_space_is_its_own_grade_space_and_costs_no_transform() {
        let grade = one_layer(vec![GradeStage {
            space: GradeSpace::LinearWorking,
            ops: vec![GradeOp::Primary(primary(|p| p.exposure = 1.0))],
        }]);
        let p = plan(&grade, false, None, 2, 1, crate::limits::Cap::NONE).unwrap();
        assert!(p.layers[0].stages[0].moves.is_none());
        let mut buf = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
        let report = run(&mut buf, 3, &Window::full(2, 1), &p, 1, None, Cancel::NONE)
            .unwrap()
            .0;
        assert_eq!(buf, vec![0.2, 0.4, 0.6, 0.8, 1.0, 1.2]);
        assert_eq!(report.layers.len(), 1);
        assert!(report.layers[0].applied);
        assert_eq!(report.layers[0].stages.len(), 1);
        assert_eq!(report.clamped_samples, ClampedSamples::Counted(0));
        assert!(report.layers[0].stages[0].ops[0].starts_with("primary: exposure +1.00"));
    }

    #[test]
    fn an_encoded_stage_round_trips_its_values_when_its_ops_are_identity() {
        let grade = one_layer(vec![GradeStage {
            space: GradeSpace::Encoded {
                space: ColourSpaceRef::Srgb,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            },
            ops: vec![GradeOp::Primary(Primary::IDENTITY)],
        }]);
        let p = plan(&grade, false, None, 2, 1, crate::limits::Cap::NONE).unwrap();
        let src = vec![0.05, 0.2, 0.7, 0.9, 0.5, 0.01];
        let mut buf = src.clone();
        run(&mut buf, 3, &Window::full(2, 1), &p, 1, None, Cancel::NONE).unwrap();
        for (a, b) in src.iter().zip(buf.iter()) {
            assert!((a - b).abs() < 2e-3, "{a} → {b}");
        }
    }

    /// Pass 129: the shapes the reach tests share.
    mod reach_fixtures {
        use super::*;
        use crate::color::grade::{
            AdjustmentSmoothing, BandAdjust, Blend, ColourGrade, Dehaze, Denoise, FringeBand,
            GradeLayer, KeyBand, LocalContrast, Sharpen, ToneBase, Vibrance, Wheel,
        };
        use crate::color::mask::{
            Contour, EdgeKey, Feather, FillRule, GuidedRefine, Mask, MaskComponent, MaskMode,
            MaskShape, Point, Polygon, Refine, RefineGuide,
        };

        pub fn smooth(radius: f32) -> Option<AdjustmentSmoothing> {
            Some(AdjustmentSmoothing {
                radius,
                strength: 1.0,
            })
        }

        pub fn sharpen() -> GradeOp {
            GradeOp::Sharpen(Sharpen {
                amount: 1.5,
                radius: 2.0,
                detail: 0.3,
                masking: 0.0,
            })
        }

        pub fn local_contrast(radius: f32) -> GradeOp {
            GradeOp::LocalContrast(LocalContrast {
                amount: 0.8,
                radius,
                midtones: 0.4,
            })
        }

        pub fn denoise(luminance: f32) -> GradeOp {
            denoise_over(luminance, 0.02)
        }

        pub fn denoise_over(luminance: f32, reach: f32) -> GradeOp {
            GradeOp::Denoise(Denoise {
                luminance,
                luminance_detail: 0.5,
                colour: 0.0,
                colour_detail: 0.5,
                reach,
            })
        }

        pub fn dehaze(amount: f32, smoothing: Option<AdjustmentSmoothing>) -> GradeOp {
            GradeOp::Dehaze(Dehaze {
                amount,
                radius: 0.01,
                smoothing,
            })
        }

        pub fn square(x0: f32, y0: f32, x1: f32, y1: f32, feather: f32) -> MaskComponent {
            MaskComponent {
                shape: MaskShape::Polygon(Polygon {
                    contours: vec![Contour {
                        points: vec![
                            Point { x: x0, y: y0 },
                            Point { x: x1, y: y0 },
                            Point { x: x1, y: y1 },
                            Point { x: x0, y: y1 },
                        ],
                    }],
                    fill_rule: FillRule::NonZero,
                }),
                mode: MaskMode::Add,
                opacity: 1.0,
                invert: false,
                feather: Feather {
                    radius: feather,
                    edge: crate::color::mask::FeatherEdge::Zero,
                },
                refine: None,
                smooth: 0.0,
                contrast: 0.0,
                shift: 0.0,
            }
        }

        pub fn mask(components: Vec<MaskComponent>) -> Mask {
            Mask {
                components,
                edge: None,
                invert: false,
                space: None,
            }
        }

        pub fn layer(stages: Vec<Vec<GradeOp>>, mask: Option<Mask>) -> GradeLayer {
            GradeLayer {
                name: String::new(),
                enabled: true,
                opacity: 1.0,
                mask,
                blend: Blend::NORMAL,
                stages: stages
                    .into_iter()
                    .map(|ops| GradeStage {
                        space: GradeSpace::LinearWorking,
                        ops,
                    })
                    .collect(),
            }
        }

        /// Every operation that reads past a pixel, every mask shape that
        /// does, smoothed and not, alone and in sequence.
        pub fn grades() -> Vec<(&'static str, Grade)> {
            let one = |ops: Vec<GradeOp>| Grade {
                layers: vec![layer(vec![ops], None)],
            };
            let edges = MaskComponent {
                shape: MaskShape::Edges(EdgeKey {
                    sigma: 0.004,
                    low: 0.05,
                    high: 0.2,
                }),
                ..square(0.0, 0.0, 1.0, 1.0, 0.01)
            };
            let refined = MaskComponent {
                refine: Some(Refine::Guided(GuidedRefine {
                    radius: 0.02,
                    epsilon: 0.01,
                    guide: RefineGuide::Luma,
                })),
                shift: 0.005,
                ..square(0.2, 0.2, 0.7, 0.8, 0.0)
            };
            let tone = |base: bool, smoothing: Option<AdjustmentSmoothing>| {
                GradeOp::Tone(Tone {
                    highlights: -0.4,
                    shadows: 0.3,
                    whites: 0.0,
                    blacks: 0.0,
                    smoothing,
                    base: base.then_some(ToneBase::Guided(crate::color::grade::GuidedBase {
                        radius: 0.01,
                        epsilon: 0.01,
                    })),
                })
            };
            let qualifier = |blur_radius: u32, smoothing| GradeOp::Qualifier {
                key: HslKey {
                    hue: Some(KeyBand {
                        centre: 120.0,
                        width: 90.0,
                        softness: 30.0,
                    }),
                    saturation: None,
                    luma: None,
                    blur_radius,
                    invert: false,
                },
                correction: Primary {
                    exposure: 0.3,
                    ..Primary::IDENTITY
                },
                smoothing,
            };
            let defringe = GradeOp::Defringe(Defringe {
                purple: FringeBand {
                    hue: KeyBand {
                        centre: 290.0,
                        width: 60.0,
                        softness: 20.0,
                    },
                    amount: 0.8,
                },
                green: FringeBand {
                    hue: KeyBand {
                        centre: 115.0,
                        width: 60.0,
                        softness: 20.0,
                    },
                    amount: 0.5,
                },
                edges: EdgeKey {
                    sigma: 0.003,
                    low: 0.05,
                    high: 0.15,
                },
            });
            let bands = HslBands {
                red: BandAdjust::IDENTITY,
                orange: BandAdjust::IDENTITY,
                yellow: BandAdjust::IDENTITY,
                green: BandAdjust::IDENTITY,
                aqua: BandAdjust::IDENTITY,
                blue: BandAdjust::IDENTITY,
                purple: BandAdjust::IDENTITY,
                magenta: BandAdjust::IDENTITY,
                smoothing: smooth(0.015),
            };
            let group = |ops: Vec<GradeOp>, feather: f32| GradeOp::Masked {
                mask: mask(vec![square(0.4, 0.4, 0.55, 0.6, feather)]),
                opacity: 1.0,
                ops,
            };
            vec![
                (
                    "nothing spatial",
                    one(vec![GradeOp::Primary(Primary::IDENTITY)]),
                ),
                ("sharpen", one(vec![sharpen()])),
                ("local contrast", one(vec![local_contrast(0.02)])),
                ("defringe", one(vec![defringe])),
                ("qualifier blur", one(vec![qualifier(4, None)])),
                (
                    "qualifier blur, smoothed",
                    one(vec![qualifier(4, smooth(0.01))]),
                ),
                ("tone base", one(vec![tone(true, None)])),
                ("tone base, smoothed", one(vec![tone(true, smooth(0.02))])),
                (
                    "smoothed vibrance",
                    one(vec![GradeOp::Vibrance(Vibrance {
                        amount: 0.4,
                        skin_protection: 0.5,
                        smoothing: smooth(0.02),
                    })]),
                ),
                (
                    "smoothed colour grade",
                    one(vec![GradeOp::ColourGrade(ColourGrade {
                        shadows: Wheel::IDENTITY,
                        midtones: Wheel::IDENTITY,
                        highlights: Wheel::IDENTITY,
                        global: Wheel::IDENTITY,
                        blending: 0.5,
                        balance: 0.0,
                        smoothing: smooth(0.01),
                    })]),
                ),
                ("smoothed hsl bands", one(vec![GradeOp::HslBands(bands)])),
                (
                    "smoothed perceptual hsl",
                    one(vec![GradeOp::PerceptualHsl(bands)]),
                ),
                ("denoise", one(vec![denoise(0.5)])),
                ("dehaze, smoothed", one(vec![dehaze(0.4, smooth(0.01))])),
                ("dehaze adding haze", one(vec![dehaze(-0.4, None)])),
                (
                    "halation",
                    one(vec![GradeOp::Halation(crate::color::grade::Halation {
                        amount: 0.5,
                        threshold: 0.6,
                        softness: 0.2,
                        radius: 0.01,
                        colour: Rgb {
                            r: 1.0,
                            g: 0.3,
                            b: 0.05,
                        },
                        space: crate::color::ColourSpaceRef::Srgb,
                    })]),
                ),
                (
                    "bloom, then halation in a masked group",
                    one(vec![
                        GradeOp::Bloom(crate::color::grade::Bloom {
                            amount: 0.3,
                            radius: 0.02,
                            source: crate::color::grade::BloomSource::All,
                            colour: Rgb {
                                r: 1.0,
                                g: 0.95,
                                b: 0.9,
                            },
                            space: crate::color::ColourSpaceRef::Srgb,
                        }),
                        group(
                            vec![GradeOp::Halation(crate::color::grade::Halation {
                                amount: 0.5,
                                threshold: 0.5,
                                softness: 0.0,
                                radius: 0.005,
                                colour: Rgb {
                                    r: 1.0,
                                    g: 0.5,
                                    b: 0.0,
                                },
                                space: crate::color::ColourSpaceRef::Srgb,
                            })],
                            0.0,
                        ),
                    ]),
                ),
                (
                    "sharpen then local contrast",
                    one(vec![sharpen(), local_contrast(0.02)]),
                ),
                (
                    "two stages",
                    Grade {
                        layers: vec![layer(
                            vec![vec![sharpen()], vec![local_contrast(0.01)]],
                            None,
                        )],
                    },
                ),
                (
                    "two layers",
                    Grade {
                        layers: vec![
                            layer(vec![vec![sharpen()]], None),
                            layer(vec![vec![local_contrast(0.01)]], None),
                        ],
                    },
                ),
                (
                    "a feathered layer mask wider than its stages",
                    Grade {
                        layers: vec![layer(
                            vec![vec![sharpen()]],
                            Some(mask(vec![square(0.2, 0.2, 0.6, 0.7, 0.03)])),
                        )],
                    },
                ),
                (
                    "an edge mask",
                    Grade {
                        layers: vec![layer(
                            vec![vec![sharpen()]],
                            Some(Mask {
                                // A mask that keys the pixels states its space.
                                space: Some(GradeSpace::LinearWorking),
                                ..mask(vec![edges.clone()])
                            }),
                        )],
                    },
                ),
                (
                    "a refined mask",
                    Grade {
                        layers: vec![layer(
                            vec![vec![GradeOp::Primary(Primary {
                                exposure: 0.5,
                                ..Primary::IDENTITY
                            })]],
                            Some(Mask {
                                space: Some(GradeSpace::LinearWorking),
                                ..mask(vec![refined.clone()])
                            }),
                        )],
                    },
                ),
                (
                    "two spatial ops in a masked group",
                    one(vec![group(vec![sharpen(), local_contrast(0.02)], 0.005)]),
                ),
                (
                    "a measuring op in a masked group",
                    one(vec![group(vec![denoise(0.4), dehaze(0.3, None)], 0.0)]),
                ),
                (
                    "a disabled layer",
                    Grade {
                        layers: vec![
                            GradeLayer {
                                enabled: false,
                                ..layer(vec![vec![local_contrast(0.05)]], None)
                            },
                            layer(vec![vec![sharpen()]], None),
                        ],
                    },
                ),
                (
                    "a layer at opacity 0",
                    Grade {
                        layers: vec![
                            GradeLayer {
                                opacity: 0.0,
                                ..layer(vec![vec![local_contrast(0.05)]], None)
                            },
                            layer(vec![vec![sharpen()]], None),
                        ],
                    },
                ),
                (
                    "sharpen with masking",
                    one(vec![GradeOp::Sharpen(Sharpen {
                        amount: 1.0,
                        radius: 0.6,
                        detail: 0.3,
                        masking: 0.5,
                    })]),
                ),
                // One or two levels: the noise key's box is the wider read.
                (
                    "denoise at one or two levels",
                    one(vec![denoise_over(0.5, 0.001)]),
                ),
                (
                    "a group mask wider than its ops",
                    one(vec![group(vec![sharpen()], 0.05)]),
                ),
                (
                    "an edge mask in a group",
                    one(vec![GradeOp::Masked {
                        mask: Mask {
                            space: Some(GradeSpace::LinearWorking),
                            ..mask(vec![edges])
                        },
                        opacity: 1.0,
                        ops: vec![sharpen()],
                    }]),
                ),
                (
                    "a refined mask in a group",
                    one(vec![GradeOp::Masked {
                        mask: Mask {
                            space: Some(GradeSpace::LinearWorking),
                            ..mask(vec![refined])
                        },
                        opacity: 1.0,
                        ops: vec![local_contrast(0.01)],
                    }]),
                ),
            ]
        }
    }

    /// Pass 129: every grade that reads past a pixel says so, and no other.
    #[test]
    fn a_spatial_grade_states_a_reach_and_a_pointwise_one_none() {
        for (what, grade) in reach_fixtures::grades() {
            grade
                .validate(None)
                .unwrap_or_else(|e| panic!("{what}: not a valid request: {e}"));
            let reach = grade_reach(&grade, "grade", 1200, 800);
            assert_eq!(
                reach.pixels == 0,
                what == "nothing spatial",
                "{what}: {reach:?}"
            );
        }
    }

    /// Pass 129: reaches add along the run, a mask beside its operations
    /// takes the wider, and the operations that measure are named by field.
    #[test]
    fn reaches_add_along_the_run_and_measuring_ops_are_named() {
        use reach_fixtures::*;
        let (w, h) = (1200u32, 800u32);
        let px = |g: &Grade| grade_reach(g, "grade", w, h).pixels;
        let one = |ops: Vec<GradeOp>| Grade {
            layers: vec![layer(vec![ops], None)],
        };
        let s = px(&one(vec![sharpen()]));
        let lc = px(&one(vec![local_contrast(0.02)]));
        assert_eq!(s, 6, "⌈3 × 2⌉");
        assert_eq!(lc, 2 * 16, "two boxes of round(0.02 × 800)");
        assert_eq!(px(&one(vec![sharpen(), local_contrast(0.02)])), s + lc);
        // A group's mask reads the group's input beside its operations.
        let group = |feather: f32| {
            one(vec![GradeOp::Masked {
                mask: mask(vec![square(0.4, 0.4, 0.55, 0.6, feather)]),
                opacity: 1.0,
                ops: vec![sharpen(), local_contrast(0.02)],
            }])
        };
        assert_eq!(
            px(&group(0.005)),
            s + lc,
            "the feather's 3 × 4 px is narrower"
        );
        assert_eq!(px(&group(0.03)), 3 * 24, "the feather's 3 × 24 px is wider");

        let measured = grade_reach(
            &Grade {
                layers: vec![
                    layer(vec![vec![dehaze(0.0, None)]], None),
                    layer(
                        vec![
                            vec![sharpen()],
                            vec![GradeOp::Masked {
                                mask: mask(vec![square(0.1, 0.1, 0.5, 0.5, 0.0)]),
                                opacity: 1.0,
                                ops: vec![denoise(0.4), dehaze(0.3, smooth(0.01))],
                            }],
                        ],
                        None,
                    ),
                ],
            },
            "grade",
            w,
            h,
        )
        .measured;
        assert_eq!(
            measured,
            vec![
                "grade.layers[1].stages[1].ops[0].ops[0]: Denoise: the noise it estimates",
                "grade.layers[1].stages[1].ops[0].ops[1]: Dehaze: the atmospheric light",
            ],
            "a dehaze at amount 0 measures nothing"
        );
    }

    /// Pass 129, item 18: a masked group's crop is padded by its operations'
    /// reaches added, since they run one after another. With the widest
    /// alone (as before), local contrast at the support's edge read
    /// sharpening's values from the crop's edge, which a run over the whole
    /// frame does not have. The reference keeps the group on the whole frame
    /// with Dehaze at amount 0 (an operation that measures keeps it there,
    /// and at 0 it touches no sample).
    #[test]
    fn a_masked_groups_crop_holds_its_operations_reaches_added() {
        use reach_fixtures::*;
        let (w, h) = (480u32, 320u32);
        // Texture at several scales, so both operations change every pixel.
        let source: Vec<f32> = (0..(w * h) as usize)
            .flat_map(|i| {
                let (x, y) = ((i % w as usize) as f32, (i / w as usize) as f32);
                let v = 0.4
                    + 0.2 * (x * 0.37).sin() * (y * 0.23).cos()
                    + 0.15 * (x * 0.05 + y * 0.031).sin()
                    + 0.05 * (((i * 2654435761) % 1000) as f32 / 1000.0);
                [v, v * 0.9 + 0.03, v * 0.8 + 0.05]
            })
            .collect();
        let group = |ops: Vec<GradeOp>| Grade {
            layers: vec![layer(
                vec![vec![GradeOp::Masked {
                    mask: mask(vec![square(0.4, 0.4, 0.55, 0.6, 0.0)]),
                    opacity: 1.0,
                    ops,
                }]],
                None,
            )],
        };
        let render = |grade: &Grade| {
            let plan = plan(grade, false, None, w, h, crate::limits::Cap::NONE).unwrap();
            let mut buf = source.clone();
            let (report, _) = run(
                &mut buf,
                3,
                &Window::full(w, h),
                &plan,
                4,
                None,
                Cancel::NONE,
            )
            .unwrap();
            (buf, report)
        };
        let (cropped, report) = render(&group(vec![sharpen(), local_contrast(0.05)]));
        let ran_over = report.layers[0].stages[0]
            .ops
            .iter()
            .find(|l| l.contains("ran over"))
            .cloned()
            .unwrap_or_default();
        assert!(
            ran_over.contains("ran over"),
            "the group was not cropped: {ran_over}"
        );
        let (whole, _) = render(&group(vec![
            sharpen(),
            local_contrast(0.05),
            dehaze(0.0, None),
        ]));
        let differing: Vec<f32> = cropped
            .iter()
            .zip(&whole)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .map(|(a, b)| (a - b).abs())
            .collect();
        assert!(
            differing.is_empty(),
            "{} of {} samples differ from the whole-frame run (largest {:e}); {ran_over}",
            differing.len(),
            cropped.len(),
            differing.iter().cloned().fold(0f32, f32::max)
        );
    }

    // ── 0.21.0: E71, E72, E19, E78, E75 ────────────────────────────────────

    fn curve_of(points: &[(f32, f32)]) -> Curve {
        Curve {
            points: points.iter().map(|&(x, y)| CurvePoint { x, y }).collect(),
        }
    }

    fn no_curves() -> Curves {
        Curves {
            master: None,
            red: None,
            green: None,
            blue: None,
            luma_vs_saturation: None,
            hue_vs_saturation: None,
            hue_vs_hue: None,
            hue_vs_luma: None,
            saturation_vs_saturation: None,
            refine_saturation: None,
        }
    }

    fn curves_on(px: [f32; 3], c: &Curves) -> [f32; 3] {
        let mut out = px;
        apply_curves(&mut out, &plan_curves(c), &mut ctx());
        out
    }

    /// A frame of varied pixels (negatives and highlights among them), run
    /// through `ops` in `space` at 1 and at 7 threads: the two must agree to
    /// the bit, and the 1-thread result is returned.
    fn at_1_and_7_threads(space: GradeSpace, ops: Vec<GradeOp>) -> Vec<f32> {
        let (w, h) = (37u32, 23u32);
        let source: Vec<f32> = (0..(w * h * 3) as usize)
            .map(|i| {
                let t = (i as f32 * 0.618_034).fract();
                if i.is_multiple_of(97) { -0.05 } else { t * 1.1 }
            })
            .collect();
        let grade = one_layer(vec![GradeStage { space, ops }]);
        grade.validate(None).unwrap();
        let plan = plan(&grade, false, None, w, h, crate::limits::Cap::NONE).unwrap();
        let mut outs = Vec::new();
        for threads in [1, 7] {
            let mut buf = source.clone();
            run(
                &mut buf,
                3,
                &Window::full(w, h),
                &plan,
                threads,
                None,
                Cancel::NONE,
            )
            .unwrap();
            outs.push(buf);
        }
        assert_eq!(bits(&outs[0]), bits(&outs[1]), "1 thread and 7 differ");
        assert_ne!(bits(&outs[0]), bits(&source), "the ops did nothing");
        outs.swap_remove(0)
    }

    fn refused_at(grade: &Grade, channels: Option<u8>) -> String {
        match grade.validate(channels) {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn hue_vs_luma_moves_a_colour_in_stops_and_leaves_a_neutral() {
        // +1 stop at every hue: a pure red doubles, a grey is untouched.
        let up = Curves {
            hue_vs_luma: Some(curve_of(&[(0.0, 1.0), (1.0, 1.0)])),
            ..no_curves()
        };
        assert_eq!(curves_on([0.4, 0.0, 0.0], &up), [0.8, 0.0, 0.0]);
        assert_eq!(curves_on([0.5, 0.5, 0.5], &up), [0.5, 0.5, 0.5]);
        // Weighted by smoothstep(0, 0.25, s): at s = 0.125, w = 0.5.
        let pale = [0.8f32, 0.7, 0.7];
        let out = curves_on(pale, &up);
        let s = (0.8 - 0.7) / 0.8;
        let g = (smoothstep(0.0, HSL_SATURATION_RAMP, s)).exp2();
        for k in 0..3 {
            assert!((out[k] - pale[k] * g).abs() < 1e-6, "{out:?}");
        }
        // Periodic: red keyed at 0 and a red just short of 360° agree.
        let bump = Curves {
            hue_vs_luma: Some(curve_of(&[(0.0, -1.0), (0.5, 0.0), (1.0, -1.0)])),
            ..no_curves()
        };
        let at_zero = curves_on([0.6, 0.0, 0.0], &bump);
        let near_360 = curves_on([0.6, 0.0, 0.0001], &bump);
        assert!((at_zero[0] - 0.3).abs() < 1e-6, "{at_zero:?}");
        assert!((near_360[0] - at_zero[0]).abs() < 1e-4, "{near_360:?}");
        // Keyed by the hue the pixel had, not the one hue_vs_hue gave it:
        // a red turned green still gets red's +1 stop.
        let turned = Curves {
            hue_vs_hue: Some(curve_of(&[(0.0, 120.0), (1.0, 120.0)])),
            hue_vs_luma: Some(curve_of(&[(0.0, 1.0), (0.2, 0.0), (0.8, 0.0), (1.0, 1.0)])),
            ..no_curves()
        };
        let out = curves_on([0.4, 0.0, 0.0], &turned);
        assert!(
            (out[1] - 0.8).abs() < 1e-6 && out[0].abs() < 1e-6,
            "{out:?}"
        );
        // hue_vs_hue is keyed by the same captured hue: a negative
        // hue_vs_saturation multiplier flips the pixel 180°, and the
        // +90° at the original hue (0°) still applies — keying by the
        // flipped hue would read the offset at 180° (here, 0°) instead.
        let flipped = Curves {
            hue_vs_saturation: Some(curve_of(&[(0.0, -1.0), (1.0, -1.0)])),
            hue_vs_hue: Some(curve_of(&[(0.0, 90.0), (0.5, 0.0), (1.0, 90.0)])),
            ..no_curves()
        };
        let out = curves_on([0.6, 0.0, 0.0], &flipped);
        // The +90° at hue 0 on the flipped (180°) colour lands at 270°:
        // green back to 0, blue holding the chroma. Keyed by the flipped
        // hue, the offset at 180° is 0 and green stays at blue's level.
        assert!(
            out[1].abs() < 1e-6 && out[2] > 0.2,
            "hue_vs_hue keyed by the flipped hue: {out:?}"
        );
        // Threads never change a sample.
        at_1_and_7_threads(
            GradeSpace::LinearWorking,
            vec![GradeOp::Curves(Curves {
                hue_vs_luma: Some(curve_of(&[(0.0, 0.5), (0.4, -0.7), (1.0, 0.5)])),
                ..no_curves()
            })],
        );
    }

    #[test]
    fn saturation_vs_saturation_scales_chroma_by_the_pixels_own_saturation() {
        // 1 up to s = 0.4, 0 from s = 0.6.
        let c = Curves {
            saturation_vs_saturation: Some(curve_of(&[
                (0.0, 1.0),
                (0.4, 1.0),
                (0.6, 0.0),
                (1.0, 0.0),
            ])),
            ..no_curves()
        };
        let vivid = curves_on([0.9, 0.1, 0.1], &c);
        let l = ctx().luma(&[0.9, 0.1, 0.1]);
        for v in vivid {
            assert!(
                (v - l).abs() < 1e-6,
                "a saturated pixel goes to its luma: {vivid:?}"
            );
        }
        let pale_in = [0.5f32, 0.45, 0.45];
        let pale = curves_on(pale_in, &c);
        for k in 0..3 {
            assert!(
                (pale[k] - pale_in[k]).abs() < 1e-6,
                "a pale one is kept: {pale:?}"
            );
        }
        // The ramp's interior: s = 0.5 exactly, where the curve is 0.5 (it
        // is point-symmetric about (0.5, 0.5) with flat tangents at 0.4 and
        // 0.6). The pixel's hue/360 (0) and its luma (≤ 0.4) both key into
        // the flat 1, so a wrong key would keep it; only the saturation
        // halves its chroma.
        let mid_in = [0.4f32, 0.2, 0.2];
        let m = Spline::new(c.saturation_vs_saturation.as_ref().unwrap()).eval(0.5);
        assert!((m - 0.5).abs() < 1e-5, "{m}");
        let l = ctx().luma(&mid_in);
        assert!(l <= 0.4, "{l}");
        let mid = curves_on(mid_in, &c);
        for k in 0..3 {
            let want = l + (mid_in[k] - l) * m;
            assert!(
                (mid[k] - want).abs() < 1e-6,
                "the chroma at s = 0.5 is halved: {mid:?}, want {want} at {k}"
            );
        }
        // x is a saturation: refused by its point outside 0..=1.
        let bad = one_layer(vec![GradeStage {
            space: encoded(ColourSpaceRef::Srgb),
            ops: vec![GradeOp::Curves(Curves {
                saturation_vs_saturation: Some(curve_of(&[(0.0, 1.0), (1.2, 1.0)])),
                ..no_curves()
            })],
        }]);
        assert_eq!(
            refused_at(&bad, None),
            "grade.layers[0].stages[0].ops[0].saturation_vs_saturation.points[1].x"
        );
        // Grey has no saturation.
        let mut grey = one_layer(vec![GradeStage {
            space: GradeSpace::LinearWorking,
            ops: vec![GradeOp::Curves(c.clone())],
        }]);
        assert_eq!(
            refused_at(&grey, Some(1)),
            "grade.layers[0].stages[0].ops[0]"
        );
        grey.layers[0].stages[0].ops = vec![GradeOp::Curves(Curves {
            hue_vs_luma: Some(curve_of(&[(0.0, 1.0), (1.0, 1.0)])),
            ..no_curves()
        })];
        assert_eq!(
            refused_at(&grey, Some(1)),
            "grade.layers[0].stages[0].ops[0]"
        );
        at_1_and_7_threads(encoded(ColourSpaceRef::Srgb), vec![GradeOp::Curves(c)]);
    }

    fn ranged(a: [f32; 4], splits: (f32, f32, f32), r: f32) -> ParametricCurve {
        ParametricCurve {
            reach: CurveReach::Range(r),
            ..parametric(a, splits)
        }
    }

    #[test]
    fn a_parametric_curves_range_reach_moves_by_the_stated_fraction() {
        let extremes = [-1.0f32, -0.4, 0.0, 0.7, 1.0];
        let combos = |f: &mut dyn FnMut([f32; 4])| {
            for i in 0..625usize {
                f([
                    extremes[i % 5],
                    extremes[i / 5 % 5],
                    extremes[i / 25 % 5],
                    extremes[i / 125 % 5],
                ]);
            }
        };
        // At the default splits the half gap is 0.0625 for shadows and
        // highlights and 0.125 for darks and lights: a Range of that size
        // gives the same points, bit for bit.
        combos(&mut |a| {
            let ends = [a[0], 0.0, 0.0, a[3]];
            let half = parametric(ends, (0.25, 0.5, 0.75)).points();
            let range = ranged(ends, (0.25, 0.5, 0.75), 0.0625).points();
            assert_eq!(half, range, "{ends:?}");
            let middle = [0.0, a[1], a[2], 0.0];
            let half = parametric(middle, (0.25, 0.5, 0.75)).points();
            let range = ranged(middle, (0.25, 0.5, 0.75), 0.125).points();
            assert_eq!(half, range, "{middle:?}");
        });
        // Shadows +1 at 0.25 lifts the 0.125 point to 0.375.
        let p = ranged([1.0, 0.0, 0.0, 0.0], (0.25, 0.5, 0.75), 0.25).points();
        assert_eq!(p[1], CurvePoint { x: 0.125, y: 0.375 });
        // Highlights +1 at 0.5 is held at the pinned end.
        let p = ranged([0.0, 0.0, 0.0, 1.0], (0.25, 0.5, 0.75), 0.5).points();
        assert_eq!(p[4].y, 1.0);
        // Monotone, pinned, inside 0..=1 at every setting.
        for splits in [(0.25, 0.5, 0.75), (0.1, 0.2, 0.9), (0.6, 0.7, 0.8)] {
            for r in [0.01, 0.25, 0.5] {
                combos(&mut |a| {
                    let points = ranged(a, splits, r).points();
                    let spline = Spline::new(&Curve {
                        points: points.clone(),
                    });
                    assert_eq!(spline.eval(0.0), 0.0);
                    assert_eq!(spline.eval(1.0), 1.0);
                    let mut last = 0.0f32;
                    for k in 0..=1000 {
                        let y = spline.eval(k as f32 / 1000.0);
                        assert!(
                            y >= last - 1e-6 && y <= 1.0 + 1e-6,
                            "{a:?} {splits:?} {r}: {last} → {y}; {points:?}"
                        );
                        last = y;
                    }
                });
            }
        }
        // Refused by field outside (0, 0.5].
        for r in [0.0, -0.1, 0.51, f32::NAN, f32::INFINITY] {
            let g = one_layer(vec![GradeStage {
                space: encoded(ColourSpaceRef::Srgb),
                ops: vec![GradeOp::ParametricCurve(ranged(
                    [0.5; 4],
                    (0.25, 0.5, 0.75),
                    r,
                ))],
            }]);
            assert_eq!(
                refused_at(&g, None),
                "grade.layers[0].stages[0].ops[0].reach",
                "{r}"
            );
        }
        at_1_and_7_threads(
            encoded(ColourSpaceRef::Srgb),
            vec![GradeOp::ParametricCurve(ranged(
                [0.8, -0.3, 0.2, -1.0],
                (0.25, 0.5, 0.75),
                0.25,
            ))],
        );
    }

    fn luma_primary(lift: f32, gamma: f32, gain: f32, mix: f32) -> LumaPrimary {
        LumaPrimary {
            lift,
            gamma,
            gain,
            mix,
        }
    }

    #[test]
    fn a_luma_primary_at_mix_0_is_the_per_channel_primary() {
        let pixels = [
            [0.6f32, 0.3, 0.2],
            [0.1, 0.4, 0.8],
            [1.7, -0.1, 0.3],
            [0.0, 0.0, 0.0],
            [-0.2, -0.3, -0.1],
        ];
        for (lift, gamma, gain) in [(0.05, 1.3, 0.9), (-0.02, 0.8, 1.2), (0.0, 1.0, 1.5)] {
            let l = luma_primary(lift, gamma, gain, 0.0);
            let p = primary(|p| {
                p.lift = Rgb {
                    r: lift,
                    g: lift,
                    b: lift,
                };
                p.gamma = Rgb {
                    r: gamma,
                    g: gamma,
                    b: gamma,
                };
                p.gain = Rgb {
                    r: gain,
                    g: gain,
                    b: gain,
                };
            });
            for px in pixels {
                let (mut a, mut b) = (px, px);
                apply_luma_primary(&mut a, &l, &mut ctx());
                primary_on(&mut b, &p, &mut ctx());
                assert_eq!(bits3(a), bits3(b), "{px:?} {l:?}");
            }
        }
    }

    #[test]
    fn a_luma_primary_at_mix_1_moves_luminance_alone() {
        let l = luma_primary(0.0, 1.4, 1.2, 1.0);
        for px in [[0.6f32, 0.3, 0.2], [0.1, 0.4, 0.8], [0.9, 0.85, 0.05]] {
            let mut out = px;
            apply_luma_primary(&mut out, &l, &mut ctx());
            // No lift: every channel scaled by one factor, so the ratios
            // (hue and saturation) are kept, and the luma is f(y).
            let k = out[0] / px[0];
            assert!((out[1] / px[1] - k).abs() < 1e-5 && (out[2] / px[2] - k).abs() < 1e-5);
            let y = ctx().luma(&px);
            assert!((ctx().luma(&out) - l.transfer(y)).abs() < 1e-5);
            // With a lift the hue is still kept (a constant added to all).
            let lifted = luma_primary(0.05, 1.4, 1.2, 1.0);
            let mut out = px;
            apply_luma_primary(&mut out, &lifted, &mut ctx());
            let hue = |v: &[f32; 3]| rgb_to_hsv(v).0;
            assert!((hue(&out) - hue(&px)).abs() < 1e-3, "{px:?} → {out:?}");
            assert!((ctx().luma(&out) - lifted.transfer(y)).abs() < 1e-5);
        }
        // A near-black pixel is held at the floor and counted.
        let mut c = ctx();
        let mut out = [1e-8f32, 0.0, 0.0];
        apply_luma_primary(&mut out, &l, &mut c);
        assert_eq!(c.clamped, 1);
        // One channel runs per channel.
        let mut grey = [0.3f32];
        apply_luma_primary(&mut grey, &l, &mut ctx());
        assert_eq!(grey[0], l.transfer(0.3));
        // Refused by field.
        let with = |l: LumaPrimary| {
            one_layer(vec![GradeStage {
                space: encoded(ColourSpaceRef::Srgb),
                ops: vec![GradeOp::LumaPrimary(l)],
            }])
        };
        let at = "grade.layers[0].stages[0].ops[0]";
        assert_eq!(
            refused_at(&with(luma_primary(0.0, 0.0, 1.0, 1.0)), None),
            format!("{at}.gamma")
        );
        assert_eq!(
            refused_at(&with(luma_primary(0.0, 1.0, 1.0, 1.5)), None),
            format!("{at}.mix")
        );
        assert_eq!(
            refused_at(&with(luma_primary(f32::NAN, 1.0, 1.0, 0.5)), None),
            format!("{at}.lift")
        );
        at_1_and_7_threads(
            encoded(ColourSpaceRef::Srgb),
            vec![GradeOp::LumaPrimary(luma_primary(0.03, 1.2, 1.1, 0.6))],
        );
    }

    fn gain_balance(kelvin: f32, tint: f32, hold: bool) -> GainBalance {
        GainBalance {
            temperature_kelvin: kelvin,
            tint,
            hold_luminance: hold,
        }
    }

    #[test]
    fn a_gain_balance_neutralises_its_white_with_one_gain_per_channel() {
        let srgb = hdr::primaries_of_code(1).unwrap();
        let warm = gain_balance_gains(&gain_balance(3000.0, 0.0, false), srgb).unwrap();
        assert!(
            warm[0] < 1.0 && warm[2] > 1.0,
            "a warm white is cooled: {warm:?}"
        );
        // In linear light the stated white's colour comes out as the
        // reference white's (6504 K on the locus, within 2e-3 of neutral:
        // ≈ (0.99942, 1.00026, 0.99914) in linear sRGB).
        let to_rgb = hdr::invert(&hdr::rgb_to_xyz(srgb));
        let rgb = |w: [f64; 3]| -> [f32; 3] {
            [0, 1, 2]
                .map(|i| (to_rgb[i][0] * w[0] + to_rgb[i][1] * w[1] + to_rgb[i][2] * w[2]) as f32)
        };
        let white = rgb(white_xyz(3000.0, 0.0));
        let reference = rgb(white_xyz(6504.0, 0.0));
        let out = [0, 1, 2].map(|i| white[i] * warm[i]);
        for i in 0..3 {
            assert!(
                (out[i] - reference[i]).abs() < 1e-5,
                "{out:?} {reference:?}"
            );
            assert!((out[i] - 1.0).abs() < 2e-3, "{out:?}");
        }
        // Held: the primaries' luminance row sums the gains to 1.
        let held = gain_balance_gains(&gain_balance(3000.0, 0.005, true), srgb).unwrap();
        let l = hdr::rgb_to_xyz(srgb)[1];
        let sum = l[0] * held[0] as f64 + l[1] * held[1] as f64 + l[2] * held[2] as f64;
        assert!((sum - 1.0).abs() < 1e-6, "{sum}");
        // Through the op, in an encoded stage: the bytes of a gain-only
        // Primary with the same gains.
        let space = encoded(ColourSpaceRef::Srgb);
        let gb = gain_balance(4200.0, -0.01, true);
        let gains = gain_balance_gains(&gb, srgb).unwrap();
        let a = at_1_and_7_threads(space.clone(), vec![GradeOp::GainBalance(gb)]);
        let b = at_1_and_7_threads(
            space,
            vec![GradeOp::Primary(primary(|p| {
                p.gain = Rgb {
                    r: gains[0],
                    g: gains[1],
                    b: gains[2],
                }
            }))],
        );
        // Bit for bit, with −0.0 read as +0.0 on both sides (a Primary's
        // lift of 0 adds +0.0, turning a −0.0 sample into +0.0; the gain
        // alone keeps its sign).
        assert_eq!(a.len(), b.len());
        for (i, (x, y)) in a.iter().zip(&b).enumerate() {
            assert_eq!(
                (x + 0.0).to_bits(),
                (y + 0.0).to_bits(),
                "sample {i}: {x} vs {y}"
            );
        }
    }

    #[test]
    fn a_gain_balance_is_refused_where_it_cannot_know_the_stage() {
        let with = |space: GradeSpace, gb: GainBalance| {
            one_layer(vec![GradeStage {
                space,
                ops: vec![GradeOp::GainBalance(gb)],
            }])
        };
        let at = "grade.layers[0].stages[0].ops[0]";
        assert_eq!(
            refused_at(
                &with(GradeSpace::LinearWorking, gain_balance(1000.0, 0.0, false)),
                None
            ),
            format!("{at}.temperature_kelvin")
        );
        assert_eq!(
            refused_at(
                &with(GradeSpace::LinearWorking, gain_balance(5000.0, 0.2, false)),
                None
            ),
            format!("{at}.tint")
        );
        assert_eq!(
            refused_at(
                &with(GradeSpace::LinearWorking, gain_balance(5000.0, 0.0, false)),
                Some(1)
            ),
            at
        );
        // Unlike WhiteBalance, an encoded stage is its place.
        with(
            encoded(ColourSpaceRef::DisplayP3),
            gain_balance(5000.0, 0.0, false),
        )
        .validate(None)
        .unwrap();
        // A white outside the stage's primaries has no gain: the warmest
        // white lies past sRGB's red–green edge (blue below 0), and a
        // strong green tint takes a mild white past it too. The whites in
        // linear sRGB (Y = 1), from a second transcription of the locus:
        // 1667 K ≈ (2.930, 0.534, −0.072); 6504 K at tint +0.1 ≈
        // (−0.132, 1.429, 0.081), its tint-free white ≈ (0.999, 1.000,
        // 0.999); in PixlRGB 1667 K ≈ (1.588, 0.688, 0.047), inside.
        let plan_field = |g: Grade| match plan(&g, false, None, 4, 4, crate::limits::Cap::NONE) {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("{:?}", other.err()),
        };
        let srgb = encoded(ColourSpaceRef::Srgb);
        assert_eq!(
            plan_field(with(srgb.clone(), gain_balance(1667.0, 0.0, false))),
            format!("{at}.temperature_kelvin")
        );
        assert_eq!(
            plan_field(with(srgb.clone(), gain_balance(6504.0, 0.1, false))),
            format!("{at}.tint")
        );
        // PixlRGB's primaries hold them.
        assert!(
            plan(
                &with(GradeSpace::LinearWorking, gain_balance(1667.0, 0.0, false)),
                false,
                None,
                4,
                4,
                crate::limits::Cap::NONE
            )
            .is_ok()
        );
        // A caller's profile: PIXL does not know its primaries.
        let icc = with(
            encoded(ColourSpaceRef::Icc(
                cms::icc_bytes(&cms::profile_for(&ColourSpaceRef::Srgb).unwrap()).unwrap(),
            )),
            gain_balance(5000.0, 0.0, false),
        );
        assert!(matches!(
            plan(&icc, false, None, 4, 4, crate::limits::Cap::NONE),
            Err(PixlError::Unsupported { operation, .. }) if operation == "gain balance without known primaries"
        ));
    }

    /// E37: a masked layer runs over its mask's support grown by its stages'
    /// reaches, and the bytes are the whole-frame run's — through a blend
    /// mode in an encoded space, a layer opacity, a feathered mask, the
    /// master's guard and a masked group inside, at 1 and 8 threads, over
    /// the whole frame and over a window of it. The reference keeps the
    /// layer on the whole frame with Dehaze at amount 0, as the group test
    /// above does.
    #[test]
    fn a_masked_layer_runs_over_its_support_and_keeps_the_whole_frames_bytes() {
        use crate::color::grade::GradeLayer;
        use reach_fixtures::*;
        let (w, h) = (480u32, 320u32);
        let source: Vec<f32> = (0..(w * h) as usize)
            .flat_map(|i| {
                let (x, y) = ((i % w as usize) as f32, (i / w as usize) as f32);
                let v = 0.4
                    + 0.2 * (x * 0.37).sin() * (y * 0.23).cos()
                    + 0.15 * (x * 0.05 + y * 0.031).sin()
                    + 0.05 * (((i * 2654435761) % 1000) as f32 / 1000.0);
                [v, v * 0.9 + 0.03, v * 0.8 + 0.05]
            })
            .collect();
        let layer_of = |ops: Vec<GradeOp>| Grade {
            layers: vec![
                layer(vec![vec![sharpen()]], None),
                GradeLayer {
                    opacity: 0.8,
                    blend: Blend {
                        mode: BlendMode::Multiply,
                        space: GradeSpace::Encoded {
                            space: ColourSpaceRef::Srgb,
                            intent: RenderingIntent::RelativeColorimetric,
                            black_point_compensation: false,
                        },
                    },
                    ..layer(
                        vec![
                            vec![GradeOp::Primary(Primary {
                                exposure: 0.4,
                                saturation: 1.6,
                                ..Primary::IDENTITY
                            })],
                            ops,
                        ],
                        Some(mask(vec![square(0.3, 0.35, 0.5, 0.6, 0.02)])),
                    )
                },
            ],
        };
        let render = |grade: &Grade, window: Window, threads: usize| {
            let plan = plan(grade, false, None, w, h, crate::limits::Cap::NONE)
                .unwrap()
                .guarded(false);
            let mut buf = Vec::with_capacity(window.width as usize * window.height as usize * 3);
            for y in window.y..window.y + window.height {
                let start = (y * w + window.x) as usize * 3;
                buf.extend_from_slice(&source[start..start + window.width as usize * 3]);
            }
            let (report, _) =
                run(&mut buf, 3, &window, &plan, threads, None, Cancel::NONE).unwrap();
            (buf, report)
        };
        let inner = |extra: Option<GradeOp>| {
            let mut ops = vec![
                sharpen(),
                local_contrast(0.03),
                GradeOp::Masked {
                    mask: mask(vec![square(0.35, 0.4, 0.45, 0.5, 0.0)]),
                    opacity: 1.0,
                    ops: vec![sharpen()],
                },
            ];
            ops.extend(extra);
            ops
        };
        let full = Window::full(w, h);
        let (whole, whole_report) = render(&layer_of(inner(Some(dehaze(0.0, None)))), full, 1);
        assert_eq!(
            whole_report.layers[1].mask.as_ref().unwrap().ran_over,
            MaskBounds {
                x: 0,
                y: 0,
                width: w,
                height: h
            },
            "the reference ran over the whole frame"
        );
        for threads in [1, 8] {
            let (cropped, report) = render(&layer_of(inner(None)), full, threads);
            let ran = report.layers[1].mask.as_ref().unwrap().ran_over;
            assert!(
                (ran.width as u64 * ran.height as u64) < (w as u64 * h as u64) / 2,
                "the layer was not cropped: {ran:?}"
            );
            assert!(report.layers[1].applied);
            let differing = cropped
                .iter()
                .zip(&whole)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            assert_eq!(differing, 0, "{threads} threads, ran over {ran:?}");
            assert_eq!(report.clamped_samples, whole_report.clamped_samples);
        }
        // A window of the frame, its margin wider than the grade's reach:
        // the window's interior is the whole render's, cut.
        let window = Window {
            frame_width: w,
            frame_height: h,
            x: 60,
            y: 40,
            width: 300,
            height: 220,
        };
        let (part, report) = render(&layer_of(inner(None)), window, 4);
        let ran = report.layers[1].mask.as_ref().unwrap().ran_over;
        assert!(ran.x >= window.x && ran.width < window.width, "{ran:?}");
        let margin = 50u32;
        for y in margin..window.height - margin {
            for x in margin..window.width - margin {
                let at = ((y * window.width + x) * 3) as usize;
                let fy = y + window.y;
                let fx = x + window.x;
                let of = ((fy * w + fx) * 3) as usize;
                for c in 0..3 {
                    assert_eq!(
                        part[at + c].to_bits(),
                        whole[of + c].to_bits(),
                        "({fx}, {fy}) channel {c}"
                    );
                }
            }
        }
    }

    /// E37: the bits of a rectangle come out in the rectangle's own order,
    /// and a pasted crop is the buffer it came from.
    #[test]
    fn crop_bits_and_paste_are_the_crops_inverse() {
        let (w, h) = (70u32, 9u32);
        let n = (w * h) as usize;
        let bits: Vec<u64> = (0..n.div_ceil(64))
            .map(|i| 0x9E37_79B9_7F4A_7C15u64.rotate_left(i as u32 * 7))
            .collect();
        let rect = MaskBounds {
            x: 61,
            y: 2,
            width: 9,
            height: 5,
        };
        let sub = crop_bits(&bits, w, rect);
        for y in 0..rect.height {
            for x in 0..rect.width {
                let i = ((rect.y + y) * w + rect.x + x) as usize;
                let k = (y * rect.width + x) as usize;
                assert_eq!(bits[i / 64] >> (i % 64) & 1, sub[k / 64] >> (k % 64) & 1);
            }
        }
        let mut back = bits.clone();
        paste_bits(&mut back, &vec![0; sub.len()], w, rect);
        for i in 0..n {
            let (x, y) = (i as u32 % w, i as u32 / w);
            let inside = (rect.x..rect.x + rect.width).contains(&x)
                && (rect.y..rect.y + rect.height).contains(&y);
            let want = if inside {
                0
            } else {
                bits[i / 64] >> (i % 64) & 1
            };
            assert_eq!(back[i / 64] >> (i % 64) & 1, want, "pixel {i}");
        }
        paste_bits(&mut back, &sub, w, rect);
        assert_eq!(back, bits, "a pasted crop of the bits is the record");
        let buf: Vec<f32> = (0..n * 3).map(|i| i as f32).collect();
        let cut = crop(&buf, 3, w, rect);
        let mut pasted = buf.clone();
        paste(&mut pasted, &vec![-1.0; cut.len()], 3, w, rect);
        assert_eq!(
            pasted.iter().filter(|v| **v == -1.0).count(),
            cut.len(),
            "only the rectangle is written"
        );
        paste(&mut pasted, &cut, 3, w, rect);
        assert_eq!(pasted, buf);
    }

    // ── Photoshop's Levels, Threshold, Posterize, GradientMap,
    //    SelectiveColour, GaussianBlur, MotionBlur and HighPass ─────────────

    use crate::color::grade::{ColourFamily, GradientStop, SelectiveAdjustment};

    fn ps_run(op: GradeOp, space: GradeSpace, buf: &mut Vec<f32>, w: u32, h: u32) -> GradeReport {
        let grade = one_layer(vec![GradeStage {
            space,
            ops: vec![op],
        }]);
        let plan = plan(&grade, false, None, w, h, Cap::NONE).unwrap();
        run(buf, 3, &Window::full(w, h), &plan, 1, None, Cancel::NONE)
            .unwrap()
            .0
    }

    fn close(got: [f32; 3], want: [f32; 3], what: &str) {
        for c in 0..3 {
            assert!(
                (got[c] - want[c]).abs() < 1e-6,
                "{what}: channel {c}: got {}, want {}",
                got[c],
                want[c]
            );
        }
    }

    #[test]
    fn photoshop_tonal_ops_apply_their_stated_formulas() {
        // Levels: t = (v − black)/(white − black) clamped, out = t^(1/γ).
        let levels_rows = [
            (
                "black and white points map to the ends, the middle stays",
                Levels {
                    black: 0.2,
                    white: 0.8,
                    gamma: 1.0,
                },
                [0.2, 0.8, 0.5],
                [0.0, 1.0, 0.5],
                0,
            ),
            (
                "gamma 2 lifts a quarter to a half",
                Levels {
                    black: 0.0,
                    white: 1.0,
                    gamma: 2.0,
                },
                [0.25, 0.25, 0.25],
                [0.5, 0.5, 0.5],
                0,
            ),
            (
                "gamma 1/2 squares a quarter",
                Levels {
                    black: 0.0,
                    white: 1.0,
                    gamma: 0.5,
                },
                [0.25, 0.25, 0.25],
                [0.0625, 0.0625, 0.0625],
                0,
            ),
            (
                "outside the points clamps, and counts",
                Levels {
                    black: 0.2,
                    white: 0.8,
                    gamma: 1.0,
                },
                [0.0, 1.0, 0.5],
                [0.0, 1.0, 0.5],
                2,
            ),
        ];
        for (what, op, px, want, clamped) in levels_rows {
            let mut got = px;
            let mut c = ctx();
            apply_levels(&mut got, &op, &mut c);
            close(got, want, what);
            assert_eq!(c.clamped, clamped, "{what}");
        }

        // Posterize: k = min(levels − 1, floor(clamp(v) × levels)) / (levels − 1).
        let posterize_rows: [(&str, u32, [f32; 3], [f32; 3]); 3] = [
            (
                "two levels: 0.49 down, 0.51 up, white stays",
                2,
                [0.49, 0.51, 1.0],
                [0.0, 1.0, 1.0],
            ),
            ("four levels", 4, [0.3, 0.99, 0.0], [1.0 / 3.0, 1.0, 0.0]),
            (
                "three levels: bins are thirds",
                3,
                [0.32, 0.5, 0.99],
                [0.0, 0.5, 1.0],
            ),
        ];
        for (what, levels, px, want) in posterize_rows {
            let mut got = px;
            apply_posterize(&mut got, &Posterize { levels }, &mut ctx());
            close(got, want, what);
        }

        // Threshold: luma ≥ level → 1 else 0, every channel.
        let at = ctx().luma(&[0.5, 0.5, 0.5]);
        let threshold_rows: [(&str, f32, [f32; 3], [f32; 3]); 4] = [
            (
                "luma exactly at the level is white",
                at,
                [0.5, 0.5, 0.5],
                [1.0, 1.0, 1.0],
            ),
            (
                "just above the level is black",
                at + 0.01,
                [0.5, 0.5, 0.5],
                [0.0, 0.0, 0.0],
            ),
            (
                "green's luma 0.7152 over 0.5",
                0.5,
                [0.0, 1.0, 0.0],
                [1.0, 1.0, 1.0],
            ),
            ("green under 0.8", 0.8, [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]),
        ];
        for (what, level, px, want) in threshold_rows {
            let mut got = px;
            apply_threshold(&mut got, &Threshold { level }, &ctx());
            close(got, want, what);
        }

        // GradientMap: luma through the piecewise-linear gradient.
        let two = GradientMap {
            stops: vec![
                GradientStop {
                    position: 0.0,
                    colour: Rgb::ZERO,
                },
                GradientStop {
                    position: 1.0,
                    colour: Rgb {
                        r: 1.0,
                        g: 0.5,
                        b: 0.0,
                    },
                },
            ],
        };
        let gradient_rows: [(&str, [f32; 3], [f32; 3]); 3] = [
            (
                "black takes the first stop",
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ),
            (
                "white takes the last stop",
                [1.0, 1.0, 1.0],
                [1.0, 0.5, 0.0],
            ),
            (
                "mid grey takes the midpoint",
                [0.5, 0.5, 0.5],
                [0.5, 0.25, 0.0],
            ),
        ];
        for (what, px, want) in gradient_rows {
            let mut got = px;
            apply_gradient_map(&mut got, &two, &mut ctx());
            close(got, want, what);
        }
        let three = GradientMap {
            stops: vec![
                GradientStop {
                    position: 0.0,
                    colour: Rgb::ZERO,
                },
                GradientStop {
                    position: 0.5,
                    colour: Rgb {
                        r: 1.0,
                        g: 0.0,
                        b: 0.0,
                    },
                },
                GradientStop {
                    position: 1.0,
                    colour: Rgb::ONE,
                },
            ],
        };
        let mut got = [0.25, 0.25, 0.25];
        apply_gradient_map(&mut got, &three, &mut ctx());
        close(got, [0.5, 0.0, 0.0], "a quarter of the way to red");
    }

    #[test]
    fn selective_colour_weights_partition_and_apply_by_hand() {
        use ColourFamily as F;
        // The nine weights are a partition of every pixel's CMYK.
        let quadruples: [[f32; 4]; 6] = [
            [0.0, 1.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 0.5],
            [0.0, 0.5, 1.0, 0.0],
            [0.37, 0.12, 0.83, 0.29],
        ];
        for cmyk in quadruples {
            let w = selective_weights(cmyk);
            let sum: f32 = w.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6, "{cmyk:?}: weights sum to {sum}");
            assert!(w.iter().all(|&x| x >= 0.0), "{cmyk:?}: {w:?}");
        }
        let weight_of = |cmyk: [f32; 4], f: F| selective_weights(cmyk)[f.index()];
        assert_eq!(weight_of([0.0, 1.0, 1.0, 0.0], F::Reds), 1.0);
        assert_eq!(weight_of([0.0, 0.0, 0.0, 0.0], F::Whites), 1.0);
        assert_eq!(weight_of([0.0, 0.0, 0.0, 1.0], F::Blacks), 1.0);
        assert_eq!(weight_of([0.0, 0.0, 0.0, 0.5], F::Neutrals), 1.0);
        // Orange (1, 0.5, 0): CMYK (0, 0.5, 1, 0), half Reds, half Yellows.
        close(
            [
                weight_of([0.0, 0.5, 1.0, 0.0], F::Reds),
                weight_of([0.0, 0.5, 1.0, 0.0], F::Yellows),
                weight_of([0.0, 0.5, 1.0, 0.0], F::Whites),
            ],
            [0.5, 0.5, 0.0],
            "orange splits Reds and Yellows",
        );
        // Pastel red (1, 0.5, 0.5): half Reds, half Whites.
        close(
            [
                weight_of([0.0, 0.5, 0.5, 0.0], F::Reds),
                weight_of([0.0, 0.5, 0.5, 0.0], F::Whites),
                weight_of([0.0, 0.5, 0.5, 0.0], F::Neutrals),
            ],
            [0.5, 0.5, 0.0],
            "pastel red splits Reds and Whites",
        );

        // By hand, through the op. Red is CMYK (0, 1, 1, 0), wholly Reds.
        let adj =
            |colour: F, cyan: f32, magenta: f32, yellow: f32, black: f32| SelectiveAdjustment {
                colour,
                cyan,
                magenta,
                yellow,
                black,
            };
        let rows: [(&str, SelectiveColour, [f32; 3], [f32; 3]); 5] = [
            (
                "Reds cyan +100% absolute takes the red out (c 0 → 1: black)",
                SelectiveColour {
                    adjustments: vec![adj(F::Reds, 1.0, 0.0, 0.0, 0.0)],
                    relative: false,
                },
                [1.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
            ),
            (
                "Reds magenta −50% absolute halves the green",
                SelectiveColour {
                    adjustments: vec![adj(F::Reds, 0.0, -0.5, 0.0, 0.0)],
                    relative: false,
                },
                [1.0, 0.0, 0.0],
                [1.0, 0.5, 0.0],
            ),
            (
                "relative cyan on a zero cyan channel does nothing",
                SelectiveColour {
                    adjustments: vec![adj(F::Reds, 1.0, 0.0, 0.0, 0.0)],
                    relative: true,
                },
                [0.5, 0.0, 0.0],
                [0.5, 0.0, 0.0],
            ),
            (
                "relative magenta −50% on dark red: m 1 → 0.5",
                SelectiveColour {
                    adjustments: vec![adj(F::Reds, 0.0, -0.5, 0.0, 0.0)],
                    relative: true,
                },
                [0.5, 0.0, 0.0],
                [0.5, 0.25, 0.0],
            ),
            (
                "Neutrals black −50% absolute on mid grey: k 0.5 → 0 (white)",
                SelectiveColour {
                    adjustments: vec![adj(F::Neutrals, 0.0, 0.0, 0.0, -0.5)],
                    relative: false,
                },
                [0.5, 0.5, 0.5],
                [1.0, 1.0, 1.0],
            ),
        ];
        for (what, op, px, want) in rows {
            let mut got = px;
            apply_selective_color(&mut got, &op, &mut ctx());
            close(got, want, what);
        }
    }

    #[test]
    fn photoshop_ops_validate_by_field_and_refuse_display_spaces() {
        let adj = |cyan: f32| SelectiveAdjustment {
            colour: ColourFamily::Reds,
            cyan,
            magenta: 0.0,
            yellow: 0.0,
            black: 0.0,
        };
        let stop = |position: f32| GradientStop {
            position,
            colour: Rgb::ZERO,
        };
        let rows: [(&str, GradeOp, &str); 19] = [
            (
                "levels: white not above black",
                GradeOp::Levels(Levels {
                    black: 0.8,
                    white: 0.2,
                    gamma: 1.0,
                }),
                "white",
            ),
            (
                "levels: gamma 0",
                GradeOp::Levels(Levels {
                    black: 0.0,
                    white: 1.0,
                    gamma: 0.0,
                }),
                "gamma",
            ),
            (
                "levels: gamma NaN",
                GradeOp::Levels(Levels {
                    black: 0.0,
                    white: 1.0,
                    gamma: f32::NAN,
                }),
                "gamma",
            ),
            (
                "threshold: level over 1",
                GradeOp::Threshold(Threshold { level: 1.5 }),
                "level",
            ),
            (
                "posterize: one level",
                GradeOp::Posterize(Posterize { levels: 1 }),
                "levels",
            ),
            (
                "posterize: no levels",
                GradeOp::Posterize(Posterize { levels: 0 }),
                "levels",
            ),
            (
                "gradient map: one stop",
                GradeOp::GradientMap(GradientMap {
                    stops: vec![stop(0.0)],
                }),
                "stops",
            ),
            (
                "gradient map: first stop not at 0",
                GradeOp::GradientMap(GradientMap {
                    stops: vec![stop(0.2), stop(1.0)],
                }),
                "stops[0].position",
            ),
            (
                "gradient map: last stop not at 1",
                GradeOp::GradientMap(GradientMap {
                    stops: vec![stop(0.0), stop(0.9)],
                }),
                "stops[1].position",
            ),
            (
                "gradient map: positions not increasing",
                GradeOp::GradientMap(GradientMap {
                    stops: vec![stop(0.0), stop(0.5), stop(0.5), stop(1.0)],
                }),
                "stops[2].position",
            ),
            (
                "gradient map: position over 1",
                GradeOp::GradientMap(GradientMap {
                    stops: vec![stop(0.0), stop(1.2)],
                }),
                "stops[1].position",
            ),
            (
                "selective colour: no adjustments",
                GradeOp::SelectiveColour(SelectiveColour {
                    adjustments: vec![],
                    relative: false,
                }),
                "adjustments",
            ),
            (
                "selective colour: delta over 1",
                GradeOp::SelectiveColour(SelectiveColour {
                    adjustments: vec![adj(1.5)],
                    relative: false,
                }),
                "adjustments[0].cyan",
            ),
            (
                "gaussian blur: sigma under Sharpen's floor",
                GradeOp::GaussianBlur(GaussianBlur { sigma: 0.1 }),
                "sigma",
            ),
            (
                "gaussian blur: sigma over Sharpen's cap",
                GradeOp::GaussianBlur(GaussianBlur { sigma: 3.5 }),
                "sigma",
            ),
            (
                "motion blur: negative distance",
                GradeOp::MotionBlur(MotionBlur {
                    distance: -1.0,
                    angle_degrees: 0.0,
                }),
                "distance",
            ),
            (
                "motion blur: distance past the cap",
                GradeOp::MotionBlur(MotionBlur {
                    distance: 1001.0,
                    angle_degrees: 0.0,
                }),
                "distance",
            ),
            (
                "motion blur: angle NaN",
                GradeOp::MotionBlur(MotionBlur {
                    distance: 1.0,
                    angle_degrees: f32::NAN,
                }),
                "angle_degrees",
            ),
            (
                "high pass: sigma 0",
                GradeOp::HighPass(HighPass { sigma: 0.0 }),
                "sigma",
            ),
        ];
        for (what, op, suffix) in rows {
            let grade = one_layer(vec![GradeStage {
                space: encoded(ColourSpaceRef::Srgb),
                ops: vec![op],
            }]);
            match grade.validate(None) {
                Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(
                    field,
                    format!("grade.layers[0].stages[0].ops[0].{suffix}"),
                    "{what}"
                ),
                other => panic!("{what}: expected InvalidRequest, got {other:?}"),
            }
        }

        // The five display ops refuse a linear stage and a log stage; the
        // blur trio runs in either.
        let display_ops: [(&str, GradeOp); 5] = [
            (
                "levels",
                GradeOp::Levels(Levels {
                    black: 0.1,
                    white: 0.9,
                    gamma: 1.5,
                }),
            ),
            ("threshold", GradeOp::Threshold(Threshold { level: 0.5 })),
            ("posterize", GradeOp::Posterize(Posterize { levels: 4 })),
            (
                "gradient map",
                GradeOp::GradientMap(GradientMap {
                    stops: vec![stop(0.0), stop(1.0)],
                }),
            ),
            (
                "selective colour",
                GradeOp::SelectiveColour(SelectiveColour {
                    adjustments: vec![adj(0.5)],
                    relative: false,
                }),
            ),
        ];
        for (what, op) in display_ops {
            for (space, operation) in [
                (
                    GradeSpace::LinearWorking,
                    "display-referred operation in linear light",
                ),
                (
                    encoded(ColourSpaceRef::LinearDisplayP3),
                    "display-referred operation in linear light",
                ),
                (
                    encoded(ColourSpaceRef::AcesCct),
                    "display-referred operation in a log space",
                ),
            ] {
                let grade = one_layer(vec![GradeStage {
                    space,
                    ops: vec![op.clone()],
                }]);
                match grade.validate(None) {
                    Err(PixlError::Unsupported { operation: got, .. }) => {
                        assert_eq!(got, operation, "{what}")
                    }
                    other => panic!("{what}: expected Unsupported, got {other:?}"),
                }
            }
            // And in the display-referred stage it belongs to, it validates.
            one_layer(vec![GradeStage {
                space: encoded(ColourSpaceRef::Srgb),
                ops: vec![op],
            }])
            .validate(None)
            .unwrap();
        }
        for op in [
            GradeOp::GaussianBlur(GaussianBlur { sigma: 1.5 }),
            GradeOp::MotionBlur(MotionBlur {
                distance: 3.0,
                angle_degrees: 20.0,
            }),
            GradeOp::HighPass(HighPass { sigma: 1.0 }),
        ] {
            one_layer(vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![op],
            }])
            .validate(None)
            .unwrap();
        }
    }

    #[test]
    fn photoshop_identities_leave_every_sample_bit_identical() {
        // Planned in LinearWorking (the display ops would be refused there
        // by validate, as a parametric curve is in the identity test above):
        // what this holds is the executor's identity branch.
        let ops: [(&str, GradeOp); 3] = [
            (
                "levels at black 0, white 1, gamma 1",
                GradeOp::Levels(Levels {
                    black: 0.0,
                    white: 1.0,
                    gamma: 1.0,
                }),
            ),
            (
                "selective colour with every delta 0",
                GradeOp::SelectiveColour(SelectiveColour {
                    adjustments: vec![SelectiveAdjustment {
                        colour: ColourFamily::Reds,
                        cyan: 0.0,
                        magenta: 0.0,
                        yellow: 0.0,
                        black: 0.0,
                    }],
                    relative: true,
                }),
            ),
            (
                "motion blur at distance 0",
                GradeOp::MotionBlur(MotionBlur {
                    distance: 0.0,
                    angle_degrees: 30.0,
                }),
            ),
        ];
        let source: Vec<f32> = [-0.3, -0.0, 0.0, 1e-8, 0.5, 1.0, 4.0, 0.18]
            .iter()
            .cycle()
            .take(8 * 4 * 3)
            .copied()
            .collect();
        for (what, op) in ops {
            let grade = one_layer(vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![op],
            }]);
            let plan = plan(&grade, false, None, 8, 4, Cap::NONE).unwrap();
            for threads in [1usize, 7] {
                let mut buf = source.clone();
                let (report, _) = run(
                    &mut buf,
                    3,
                    &Window::full(8, 4),
                    &plan,
                    threads,
                    None,
                    Cancel::NONE,
                )
                .unwrap();
                assert_eq!(bits(&buf), bits(&source), "{what} at {threads} threads");
                assert_eq!(
                    report.clamped_samples,
                    ClampedSamples::Counted(0),
                    "{what} clamped at identity"
                );
            }
        }
    }

    #[test]
    fn posterize_runs_in_an_srgb_stage_as_documented() {
        // Working (linear) neutral grey whose sRGB encoding is the stated
        // value, so the stage's own values are 0.49 and 0.51.
        let lin = |enc: f64| -> f32 {
            let v = if enc <= 0.04045 {
                enc / 12.92
            } else {
                ((enc + 0.055) / 1.055).powf(2.4)
            };
            v as f32
        };
        let mut buf = Vec::new();
        for enc in [0.49f64, 0.51, 0.0, 1.0] {
            let g = lin(enc);
            buf.extend_from_slice(&[g, g, g]);
        }
        let report = ps_run(
            GradeOp::Posterize(Posterize { levels: 2 }),
            encoded(ColourSpaceRef::Srgb),
            &mut buf,
            4,
            1,
        );
        let want = [0.0f32, 1.0, 0.0, 1.0];
        for (i, px) in buf.as_chunks::<3>().0.iter().enumerate() {
            for &v in px {
                assert!(
                    (v - want[i]).abs() < 1e-5,
                    "pixel {i}: got {v}, want {}",
                    want[i]
                );
            }
        }
        assert!(
            report.layers[0].stages[0].ops[0].contains("posterize: 2 levels"),
            "{}",
            report.layers[0].stages[0].ops[0]
        );
    }

    #[test]
    fn gaussian_blur_of_a_constant_frame_is_bit_identical_and_high_pass_is_the_pedestal() {
        for sigma in [0.5f32, 1.0, 2.0, 3.0] {
            let source = vec![0.37f32; 8 * 8 * 3];
            let mut buf = source.clone();
            ps_run(
                GradeOp::GaussianBlur(GaussianBlur { sigma }),
                GradeSpace::LinearWorking,
                &mut buf,
                8,
                8,
            );
            assert_eq!(bits(&buf), bits(&source), "sigma {sigma}");
            let mut buf = source.clone();
            ps_run(
                GradeOp::HighPass(HighPass { sigma }),
                GradeSpace::LinearWorking,
                &mut buf,
                8,
                8,
            );
            assert!(
                buf.iter().all(|&v| v.to_bits() == 0.5f32.to_bits()),
                "sigma {sigma}: a constant frame's high pass is exactly 0.5"
            );
        }
    }

    #[test]
    fn motion_blur_taps_average_and_a_single_tap_is_exact() {
        // 3×1, distance 2 at 0°: two taps at ±1 px, mirrored edges. The
        // middle sees both neighbours (0); each end sees its neighbour and
        // the mirror of it (the middle value, both ways).
        let mut buf: Vec<f32> = [0.0f32, 0.9, 0.0].iter().flat_map(|&g| [g, g, g]).collect();
        ps_run(
            GradeOp::MotionBlur(MotionBlur {
                distance: 2.0,
                angle_degrees: 0.0,
            }),
            GradeSpace::LinearWorking,
            &mut buf,
            3,
            1,
        );
        assert_eq!(
            bits(&buf),
            bits(&[0.9f32, 0.9, 0.9, 0.0, 0.0, 0.0, 0.9, 0.9, 0.9]),
            "taps"
        );

        // Distance under 1 is one tap (ceil), on the pixel itself.
        let source: Vec<f32> = (0..4 * 2 * 3).map(|i| (i as f32) * 0.13 - 0.4).collect();
        let mut buf = source.clone();
        ps_run(
            GradeOp::MotionBlur(MotionBlur {
                distance: 0.4,
                angle_degrees: 75.0,
            }),
            GradeSpace::LinearWorking,
            &mut buf,
            4,
            2,
        );
        assert_eq!(bits(&buf), bits(&source), "one tap");
    }

    #[test]
    fn the_blur_ops_are_thread_free_and_their_region_is_the_full_render_cut() {
        let (w, h) = (40u32, 30u32);
        let source: Vec<f32> = (0..(w * h * 3) as usize)
            .map(|i| (((i * 73 + 11) % 997) as f32) / 997.0 * 1.7 - 0.2)
            .collect();
        let rows: [(&str, GradeOp, usize); 3] = [
            (
                "gaussian blur σ1.5",
                GradeOp::GaussianBlur(GaussianBlur { sigma: 1.5 }),
                5,
            ),
            (
                "motion blur 6px at 35°",
                GradeOp::MotionBlur(MotionBlur {
                    distance: 6.0,
                    angle_degrees: 35.0,
                }),
                4,
            ),
            (
                "high pass σ1",
                GradeOp::HighPass(HighPass { sigma: 1.0 }),
                3,
            ),
        ];
        for (what, op, reach) in rows {
            // The stated reach is the request's.
            let grade = one_layer(vec![GradeStage {
                space: GradeSpace::LinearWorking,
                ops: vec![op.clone()],
            }]);
            let full_plan = plan(&grade, false, None, w, h, Cap::NONE).unwrap();
            assert_eq!(
                grade_reach(&grade, "grade", w, h).pixels,
                reach,
                "{what}: request reach"
            );

            let mut whole = source.clone();
            run(
                &mut whole,
                3,
                &Window::full(w, h),
                &full_plan,
                1,
                None,
                Cancel::NONE,
            )
            .unwrap();
            // The same at 7 threads, bit for bit.
            let mut threaded = source.clone();
            run(
                &mut threaded,
                3,
                &Window::full(w, h),
                &full_plan,
                7,
                None,
                Cancel::NONE,
            )
            .unwrap();
            assert_eq!(bits(&threaded), bits(&whole), "{what}: threads");

            // A window of the frame, its interior past the reach from its
            // edges: the whole render, cut.
            let window = Window {
                frame_width: w,
                frame_height: h,
                x: 8,
                y: 6,
                width: 20,
                height: 18,
            };
            let rect = crate::color::mask::MaskBounds {
                x: window.x,
                y: window.y,
                width: window.width,
                height: window.height,
            };
            let mut part = crop(&source, 3, w, rect);
            run(&mut part, 3, &window, &full_plan, 4, None, Cancel::NONE).unwrap();
            let margin = (reach + 2) as u32;
            for y in margin..window.height - margin {
                for x in margin..window.width - margin {
                    let at = ((y * window.width + x) * 3) as usize;
                    let of = (((y + window.y) * w + x + window.x) * 3) as usize;
                    for c in 0..3 {
                        assert_eq!(
                            part[at + c].to_bits(),
                            whole[of + c].to_bits(),
                            "{what} at ({}, {}) channel {c}",
                            x + window.x,
                            y + window.y
                        );
                    }
                }
            }
        }
    }
}

/// E73 and E74: a log stage and the log wheels, planned and run.
#[cfg(test)]
mod log_space_tests {
    use super::*;
    use crate::color::grade::{Blend, CurvePoint, GradeLayer, GradeStage, Vignette};
    use crate::color::log::{LogCurve, LogMove};

    fn log_space(space: ColourSpaceRef) -> GradeSpace {
        GradeSpace::Encoded {
            space,
            intent: RenderingIntent::RelativeColorimetric,
            black_point_compensation: false,
        }
    }

    fn layer(space: GradeSpace, ops: Vec<GradeOp>) -> Grade {
        Grade {
            layers: vec![GradeLayer {
                name: String::new(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: vec![GradeStage { space, ops }],
            }],
        }
    }

    fn rgb(r: f32, g: f32, b: f32) -> Rgb {
        Rgb { r, g, b }
    }

    fn wheels(offset: Rgb) -> LogWheels {
        LogWheels {
            shadow: rgb(0.02, -0.01, 0.0),
            midtone: rgb(0.0, 0.004, -0.006),
            highlight: rgb(-0.01, 0.0, 0.015),
            offset,
            low_range: 0.3,
            high_range: 0.5,
            transition: 0.04,
            smoothing: None,
        }
    }

    const LOGS: [ColourSpaceRef; 3] = [
        ColourSpaceRef::AcesCct,
        ColourSpaceRef::DavinciIntermediate,
        ColourSpaceRef::PixlLog,
    ];

    /// Linear working values from deep shadow to a highlight 6× white, with
    /// a negative channel (a colour outside the stage's primaries).
    fn scene() -> Vec<f32> {
        let mut out = Vec::new();
        for i in 0..48 {
            let l = 0.002 * 1.18f32.powi(i);
            out.extend_from_slice(&[l, 0.8 * l + 0.001, 1.1 * l]);
        }
        out[5] = -0.003;
        out
    }

    fn render(grade: &Grade, buf: &mut Vec<f32>, threads: usize) -> GradeReport {
        let px = (buf.len() / 3) as u32;
        let p = plan(grade, false, None, px, 1, Cap::NONE).unwrap();
        run(
            buf,
            3,
            &Window::full(px, 1),
            &p,
            threads,
            None,
            Cancel::NONE,
        )
        .unwrap()
        .0
    }

    #[test]
    fn a_log_stage_is_entered_and_left_by_its_formulas() {
        for space in LOGS {
            let curve = LogCurve::of(&space).unwrap();
            let w = wheels(rgb(0.003, 0.0, -0.002));
            let grade = layer(log_space(space.clone()), vec![GradeOp::LogWheels(w)]);
            let mut got = scene();
            render(&grade, &mut got, 1);
            // By hand: in, the wheels, out.
            let mut want = scene();
            LogMove::new(curve, 3, true).apply(&mut want, 1);
            crate::color::effects::log_wheels(&mut want, 3, &w, curve.luma(), 1).unwrap();
            LogMove::new(curve, 3, false).apply(&mut want, 1);
            assert_eq!(
                got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                want.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
                "{space:?}"
            );
            let p = plan(&grade, false, None, 2, 1, Cap::NONE).unwrap();
            assert_eq!(p.layers[0].stages[0].luma, curve.luma());
            assert!(
                p.layers[0].stages[0]
                    .moves
                    .as_ref()
                    .is_some_and(|m| m.enter.is_analytic() && m.leave.is_analytic())
            );
        }
    }

    #[test]
    fn an_identity_op_in_a_log_stage_round_trips_the_scene() {
        for space in LOGS {
            let grade = layer(
                log_space(space.clone()),
                vec![GradeOp::Primary(Primary::IDENTITY)],
            );
            let src = scene();
            let mut buf = src.clone();
            render(&grade, &mut buf, 3);
            for (got, want) in buf.as_chunks::<3>().0.iter().zip(src.as_chunks::<3>().0) {
                let top = want.iter().fold(0f32, |m, x| m.max(x.abs()));
                for (a, b) in got.iter().zip(want) {
                    assert!((a - b).abs() <= 4e-6 * top, "{space:?}: {got:?} {want:?}");
                }
            }
        }
    }

    #[test]
    fn a_kept_cube_is_the_parsed_one_until_its_file_changes() {
        let cache = RenderCache::new(1 << 20);
        let resources = Resources::empty();
        let path = std::env::temp_dir().join(format!("pixl-kept-cube-{}", std::process::id()));
        let named = path.to_str().expect("utf-8").to_owned();
        let grade = layer(
            GradeSpace::LinearWorking,
            vec![GradeOp::Lut {
                lut: LutRef::Path(named),
                amount: 1.0,
                out_of_domain: OutOfDomain::Clamp,
            }],
        );
        let table = || {
            let luts = Some((&*cache, &resources));
            let plan = plan_at(&grade, "grade", false, None, 1, 1, Cap::NONE, luts).expect("plans");
            let PlannedOp::Lut { lut, .. } = &plan.layers[0].stages[0].ops[0] else {
                panic!("a LUT planned as another op");
            };
            lut.clone()
        };
        let bits = |t: &Lut| t.table.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        for text in ["0 0 0\n1 1 1\n", "0 0 0\n0.5 0.25 0.125\n"] {
            let text = format!("LUT_1D_SIZE 2\n{text}");
            std::fs::write(&path, &text).expect("written");
            let (made, kept) = (table(), table());
            let parsed = lut::parse_cube(&text, "lut").expect("parses");
            assert_eq!(bits(&made), bits(&parsed));
            assert!(Arc::ptr_eq(&made, &kept));
        }
        std::fs::remove_file(&path).expect("removed");
    }

    #[test]
    fn a_log_stage_is_the_same_at_any_thread_count() {
        for space in LOGS {
            let grade = layer(
                log_space(space.clone()),
                vec![
                    GradeOp::LogWheels(wheels(rgb(0.001, 0.002, 0.0))),
                    GradeOp::Primary(Primary {
                        contrast: 1.3,
                        contrast_pivot: 0.4135884,
                        ..Primary::IDENTITY
                    }),
                ],
            );
            let at = |threads| {
                let mut b = scene();
                render(&grade, &mut b, threads);
                b.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            };
            assert_eq!(at(1), at(7), "{space:?}");
        }
    }

    #[test]
    fn a_curve_reaches_above_one_in_a_log_stage() {
        let curve = GradeOp::Curves(Curves {
            master: Some(Curve {
                points: vec![
                    CurvePoint { x: 0.0, y: 0.0 },
                    CurvePoint { x: 0.5, y: 0.55 },
                    CurvePoint { x: 1.4, y: 1.4 },
                ],
            }),
            red: None,
            green: None,
            blue: None,
            luma_vs_saturation: None,
            hue_vs_saturation: None,
            hue_vs_hue: None,
            hue_vs_luma: None,
            saturation_vs_saturation: None,
            refine_saturation: None,
        });
        // And in linear Display P3, which is linear light as linear sRGB is.
        for space in [
            log_space(ColourSpaceRef::AcesCct),
            log_space(ColourSpaceRef::LinearDisplayP3),
        ] {
            let grade = layer(space, vec![curve.clone()]);
            grade.validate(None).unwrap();
            plan(&grade, false, None, 2, 1, Cap::NONE).unwrap();
        }
    }

    /// A domain too narrow to divide by is refused at plan time by the op's
    /// own path, at `amount` 0 too.
    #[test]
    fn a_lut_domain_narrower_than_the_floor_is_refused_at_plan_time() {
        for amount in [0.0, 1.0] {
            let grade = layer(
                log_space(ColourSpaceRef::Srgb),
                vec![GradeOp::Lut {
                    lut: LutRef::Cube(
                        "LUT_1D_SIZE 2\nDOMAIN_MAX 1e-7 1e-7 1e-7\n0 0 0\n1 1 1\n".into(),
                    ),
                    amount,
                    out_of_domain: OutOfDomain::Clamp,
                }],
            );
            match plan(&grade, false, None, 2, 1, Cap::NONE) {
                Err(PixlError::InvalidRequest { field, .. }) => {
                    assert!(field.ends_with(".ops[0].lut"), "{field}")
                }
                other => panic!("amount {amount}: {:?}", other.err()),
            }
        }
    }

    fn refusal(grade: &Grade) -> (String, String) {
        match grade.validate(None) {
            Err(PixlError::InvalidRequest { field, .. }) => ("invalid".into(), field),
            Err(PixlError::Unsupported { operation, .. }) => ("unsupported".into(), operation),
            other => panic!("expected a refusal, got {other:?}"),
        }
    }

    #[test]
    fn log_wheels_are_refused_in_linear_light_and_by_field() {
        let w = GradeOp::LogWheels(wheels(Rgb::ZERO));
        for space in [
            GradeSpace::LinearWorking,
            log_space(ColourSpaceRef::LinearSrgb),
            log_space(ColourSpaceRef::LinearPixlRgb),
            log_space(ColourSpaceRef::LinearDisplayP3),
        ] {
            assert_eq!(
                refusal(&layer(space, vec![w.clone()])),
                ("unsupported".into(), "log wheels in linear light".into())
            );
        }
        // Accepted in a log space, a display-referred one and a signal.
        for space in [
            ColourSpaceRef::AcesCct,
            ColourSpaceRef::Srgb,
            ColourSpaceRef::Rec2100Pq,
        ] {
            layer(log_space(space), vec![w.clone()])
                .validate(None)
                .unwrap();
        }
        let field = |f: &dyn Fn(&mut LogWheels)| {
            let mut v = wheels(Rgb::ZERO);
            f(&mut v);
            refusal(&layer(
                log_space(ColourSpaceRef::AcesCct),
                vec![GradeOp::LogWheels(v)],
            ))
            .1
        };
        let at = |f: &str| format!("grade.layers[0].stages[0].ops[0].{f}");
        assert_eq!(field(&|v| v.high_range = 0.33), at("high_range"));
        assert_eq!(field(&|v| v.transition = -0.01), at("transition"));
        assert_eq!(field(&|v| v.low_range = f32::NAN), at("low_range"));
        assert_eq!(field(&|v| v.offset.g = f32::INFINITY), at("offset.g"));
        // A single-channel image takes neutral wheels only.
        let grey = layer(
            log_space(ColourSpaceRef::GenericGray22),
            vec![GradeOp::LogWheels(wheels(Rgb::ZERO))],
        );
        match plan(&grey, true, None, 2, 1, Cap::NONE).map(|_| ()) {
            Err(PixlError::InvalidRequest { field, .. }) => {
                assert_eq!(field, at("shadow"))
            }
            other => panic!("{other:?}"),
        }
    }

    #[test]
    fn a_log_stage_refuses_what_needs_linear_light_or_white_at_one() {
        let s = log_space(ColourSpaceRef::DavinciIntermediate);
        assert_eq!(
            refusal(&layer(
                s.clone(),
                vec![GradeOp::WhiteBalance(WhiteBalance {
                    temperature_kelvin: 5000.0,
                    tint: 0.0,
                })]
            )),
            (
                "unsupported".into(),
                "white balance in an encoded space".into()
            )
        );
        let paint = GradeOp::Vignette(Vignette {
            amount: -0.5,
            midpoint: 0.5,
            roundness: 0.0,
            feather: 0.5,
            style: VignetteStyle::PaintOverlay,
            centre: crate::color::mask::Point { x: 0.5, y: 0.5 },
            half_size: crate::color::mask::Point { x: 0.5, y: 0.5 },
            rotation_degrees: 0.0,
        });
        assert_eq!(
            refusal(&layer(s.clone(), vec![paint])),
            (
                "unsupported".into(),
                "display-referred operation in a log space".into()
            )
        );
        let mut screen = layer(
            GradeSpace::LinearWorking,
            vec![GradeOp::Primary(Primary::IDENTITY)],
        );
        screen.layers[0].blend = Blend {
            mode: BlendMode::Screen,
            space: s,
        };
        assert_eq!(
            refusal(&screen),
            ("unsupported".into(), "blend mode in a log space".into())
        );
    }

    #[test]
    fn a_log_space_has_no_profile_and_states_its_luma() {
        for space in LOGS {
            assert!(space.is_log() && space.cicp().is_none());
            assert!(cms::profile_for(&space).is_err());
            assert!(hdr::primaries_of_space(&space).is_none());
            let w = hdr::luma_weights(&space).unwrap();
            assert!(
                (w.iter().sum::<f32>() - 1.0).abs() < 1e-5,
                "{space:?} {w:?}"
            );
        }
        assert!(!ColourSpaceRef::Srgb.is_log());
    }
}

/// A run of pointwise ops is one walk over chunks: the same samples, counts
/// and refusal as the ops one at a time.
#[cfg(test)]
mod walk_tests {
    use super::*;
    use crate::color::grade::{Blend, GradeLayer, GradeStage};
    use crate::sanity::Checks;

    /// Enough pixels for several chunks, on one row.
    const PIXELS: usize = 100_000;

    fn mixer(red: [f32; 3], green: [f32; 3], blue: [f32; 3]) -> GradeOp {
        let rgb = |v: [f32; 3]| Rgb {
            r: v[0],
            g: v[1],
            b: v[2],
        };
        GradeOp::ChannelMixer(ChannelMixer {
            red: rgb(red),
            green: rgb(green),
            blue: rgb(blue),
        })
    }

    fn graded(
        ops: Vec<GradeOp>,
        buf: &mut Vec<f32>,
        threads: usize,
        checks: &Checks,
    ) -> Result<GradeReport, PixlError> {
        let grade = Grade {
            layers: vec![GradeLayer {
                name: String::new(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: vec![GradeStage {
                    space: GradeSpace::LinearWorking,
                    ops,
                }],
            }],
        };
        let width = (buf.len() / 3) as u32;
        let plan = plan(&grade, false, None, width, 1, Cap::NONE)?;
        run_checked(
            buf,
            3,
            &Window::full(width, 1),
            &plan,
            threads,
            None,
            Cancel::NONE,
            checks,
            &mut HeldRun::off(),
            "grade",
        )
        .map(|(report, _)| report)
    }

    #[test]
    fn a_walk_gives_each_op_over_every_pixel() {
        let input: Vec<f32> = (0..3 * PIXELS).map(|i| (i % 997) as f32 / 800.0).collect();
        let (black, white) = (0.1f32, 0.9f32);
        let ops = vec![
            mixer([0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]),
            GradeOp::Levels(Levels {
                black,
                white,
                gamma: 1.0,
            }),
        ];
        // By hand: the channels rotated, then the levels, counting what they
        // clamp.
        let mut clamped = 0u64;
        let want: Vec<u32> = input
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|p| [p[1], p[2], p[0]])
            .map(|v| {
                clamped += u64::from(v < black || v > white);
                ((v - black) / (white - black)).clamp(0.0, 1.0).to_bits()
            })
            .collect();
        for threads in [1, 3, 8] {
            let mut got = input.clone();
            let checks = Checks::new();
            let report = graded(ops.clone(), &mut got, threads, &checks).unwrap();
            let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
            assert!(got == want, "{threads} threads");
            assert_eq!(
                report.clamped_samples,
                crate::color::grade::ClampedSamples::Counted(clamped)
            );
            let of_ops: Vec<u64> = checks
                .take()
                .iter()
                .filter(|c| c.op.is_some())
                .map(|c| c.samples)
                .collect();
            assert_eq!(of_ops, [3 * PIXELS as u64; 2], "one check an op");
        }
    }

    #[test]
    fn the_earliest_op_refuses_whichever_chunk_found_it() {
        // The second op makes a NaN (∞ − ∞) in the last chunk; the third
        // makes an ∞ in the first.
        let mut input = vec![0.5f32; 3 * PIXELS];
        let late = PIXELS - 5;
        input[3 * late] = f32::MAX;
        input[3 * late + 1] = f32::MAX;
        input[3 * 7 + 2] = f32::MAX;
        let ops = vec![
            mixer([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            mixer([2.0, -2.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]),
            mixer([1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]),
        ];
        for threads in [1, 3, 8] {
            let mut got = input.clone();
            let e = graded(ops.clone(), &mut got, threads, &Checks::new()).unwrap_err();
            assert_eq!(
                e,
                PixlError::invariant(
                    "grade",
                    format!(
                        "grade.layers[0].stages[0].ops[1]: NaN at pixel ({late}, 0) channel 0; 1 sample(s) not finite"
                    )
                ),
                "{threads} threads"
            );
        }
    }
}
