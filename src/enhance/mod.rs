//! The enhance chain: better pixels than the file's plain decode, made before
//! the grade sees them (`ConvertRequest::enhance`).
//!
//! [`jpeg`] rebuilds a JPEG from its DCT coefficients (`JpegReconstruct`); it
//! stands in for the decoder, needs no model and no build feature. The model
//! steps — `Model` (×1: denoise, deblur, artifact removal) and `Upscale`
//! (×s) — run here, in order, over the oriented frame, through
//! [`crate::ai`].
//!
//! Each model step is shown the frame in the space it names
//! (`ModelSpace`): the frame moves from the encoding it came in to that
//! space once, with Little CMS in `f32`, and nothing is rounded between
//! steps. A grey frame is shown to a model as
//! three equal channels and comes back as their mean. Samples outside
//! `0..=1` are clipped on the way into a model and counted; a model's answer
//! is clamped into `0..=1` and counted. A `Model` step's answer is blended
//! with what it was shown, `x + strength · (model(x) − x)`; an `Upscale`
//! step's is the frame from then on, `scale` times the size, and alpha is
//! enlarged as the step says (a `Model` step leaves alpha as it was); an
//! upscale's colour is premultiplied by its alpha for the model and divided
//! back by the enlarged alpha after (item 7), as a kernel resample does. The
//! chain hands the colour stage an `f32` frame in the source's own
//! encoding, so the rest of the request rounds once.
//!
//! A `ModelSpace::PixlRgb` step (Pass 137) is shown the working space's
//! linear samples through its stated curve instead: the frame is moved into
//! linear PixlRGB (the ingest's own move, relative + BPC), each sample is
//! encoded into `−1..=1` (what lies past the curve's peak is clamped and
//! counted, the rest above white and below black is kept), the answer is
//! clamped into `−1..=1` and counted, blended there with what the model was
//! shown, and decoded. The curve works per sample on stated constants, so
//! tiles, a region and the thread count see the same numbers.

// JPEG reconstruction, or without `jpeg` its refusal.
#[cfg_attr(not(feature = "jpeg"), path = "jpeg_absent.rs")]
pub(crate) mod jpeg;

use crate::request::{EnhanceStep, JpegReconstructReport};

/// A reconstructed JPEG: `f32` samples in the file's own encoding, `0..=1`
/// nominal and unclamped, interleaved `channels` per pixel.
pub(crate) struct Reconstructed {
    pub width: u32,
    pub height: u32,
    pub channels: u8,
    pub samples: Vec<f32>,
    pub report: JpegReconstructReport,
}

/// The steps of a chain that run models: everything after a leading
/// `JpegReconstruct`, and the index of the first of them in the request.
pub(crate) fn model_steps(steps: &[EnhanceStep]) -> (&[EnhanceStep], usize) {
    match steps {
        [EnhanceStep::JpegReconstruct(_), rest @ ..] => (rest, 1),
        all => (all, 0),
    }
}

/// The field of the first step that cannot take an unbounded frame (a
/// `RawMode::Scene` develop, a float file), or `None` when every step is a
/// `Model` step shown `ModelSpace::PixlRgb`, whose curve carries what lies
/// above white and below black as far as its peak. `first` is the index of
/// `steps[0]` in the request. A `Model` step in an encoded space clips its
/// input to 0..1 (`enhance[i].model_space`); an `Upscale` or
/// `JpegReconstruct` step takes no unbounded frame at all (`enhance[i]`).
pub(crate) fn unbounded_refused_by(steps: &[EnhanceStep], first: usize) -> Option<String> {
    steps.iter().enumerate().find_map(|(i, step)| match step {
        EnhanceStep::Model(e) if matches!(e.model_space, crate::ai::ModelSpace::PixlRgb { .. }) => {
            None
        }
        EnhanceStep::Model(_) => Some(format!("enhance[{}].model_space", first + i)),
        EnhanceStep::Upscale(_) | EnhanceStep::JpegReconstruct(_) => {
            Some(format!("enhance[{}]", first + i))
        }
    })
}

/// A float source (a float TIFF, EXR or JPEG XL; a `RawMode::Scene`
/// develop) is unbounded: it goes through `steps` only when every one is a
/// `Model` step shown `ModelSpace::PixlRgb` (E70, 0.21.0). The frame then
/// enters linear PixlRGB exactly as the ingest moves it (through the
/// source's profile, relative + BPC), so the chain keeps above white what
/// the conversion without it keeps. Any other step is refused by its field.
pub(crate) fn float_source_steps(
    steps: &[EnhanceStep],
    first: usize,
) -> Result<(), crate::error::PixlError> {
    match unbounded_refused_by(steps, first) {
        None => Ok(()),
        Some(field) => Err(crate::error::PixlError::invalid(
            &field,
            "the source is 32-bit float, unbounded, and only a Model step shown ModelSpace::PixlRgb takes it (a step in an encoded space clips its input to 0..1; an upscaler takes no unbounded frame) — show the step ModelSpace::PixlRgb, remove it, or bring the source to an integer depth in a conversion of its own",
        )),
    }
}

/// The frame size after the chain: every `Upscale` step's factor, applied.
pub(crate) fn size_after(steps: &[EnhanceStep], (w, h): (u32, u32)) -> (u32, u32) {
    steps.iter().fold((w, h), |(w, h), s| match s {
        EnhanceStep::Upscale(u) => (w * u.scale as u32, h * u.scale as u32),
        _ => (w, h),
    })
}

pub(crate) use models::run_models;

mod models {
    use std::time::Instant;

    use lcms2::Profile;

    use crate::ai::runtime::{Extras, ImageModel};
    use crate::ai::tiling::{
        TileModel, TilePart, run_tiled_part, run_tiled_with, tiled_reads, tiles_of,
    };
    use crate::ai::{ConditionValue, Conditioning, ModelInput, ModelRef, ModelSpace, TensorSpec};
    use crate::cancel::Cancel;
    use crate::color::apply::{FloatFrame, Pixels, Plan, clamp_unit, samples_to_f32};
    use crate::color::cms;
    use crate::color::mask::MaskBounds;
    use crate::color::{ColourSpaceRef, RenderingIntent};
    use crate::error::PixlError;
    use crate::request::{AlphaUpscale, EnhanceStep, EnhanceStepReport, ModelStepReport};
    use crate::resize;

    /// The frame between steps: three channels, in `space`.
    struct Frame {
        width: u32,
        height: u32,
        rgb: Vec<f32>,
        space: Held,
        alpha: Option<Vec<f32>>,
    }

    /// What the frame's samples are between steps.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    enum Held {
        Srgb,
        /// The encoding the frame came in and leaves in.
        SourceEncoding,
        /// Linear PixlRGB (the working space), unclamped: what a
        /// `ModelSpace::PixlRgb` step encodes from and decodes to, whatever
        /// its curve.
        Linear,
    }

    /// The space the frame is held in for a step shown `space`.
    fn held_for(space: ModelSpace) -> Held {
        match space {
            ModelSpace::Srgb => Held::Srgb,
            ModelSpace::PixlRgb { .. } => Held::Linear,
        }
    }

    /// What one model step is, whichever variant carries it.
    struct Step<'a> {
        model: &'a ModelRef,
        space: ModelSpace,
        input: &'a TensorSpec,
        output: &'a TensorSpec,
        tiling: &'a ModelInput,
        scale: u32,
        strength: f32,
        conditioning: &'a [Conditioning],
        alpha: Option<AlphaUpscale>,
    }

    fn step_of(s: &EnhanceStep) -> Option<Step<'_>> {
        match s {
            EnhanceStep::Model(e) => Some(Step {
                model: &e.model,
                space: e.model_space,
                input: &e.input,
                output: &e.output,
                tiling: &e.tiling,
                scale: 1,
                strength: e.strength,
                conditioning: &e.conditioning,
                alpha: None,
            }),
            EnhanceStep::Upscale(u) => Some(Step {
                model: &u.model,
                space: u.model_space,
                input: &u.input,
                output: &u.output,
                tiling: &u.tiling,
                scale: u.scale as u32,
                strength: 1.0,
                conditioning: &[],
                alpha: Some(u.alpha),
            }),
            EnhanceStep::JpegReconstruct(_) => None,
        }
    }

    /// Three equal channels from one.
    fn spread(grey: &[f32]) -> Vec<f32> {
        grey.iter().flat_map(|&g| [g, g, g]).collect()
    }

    /// The mean of each pixel's three channels.
    fn mean3(rgb: &[f32]) -> Vec<f32> {
        rgb.as_chunks::<3>()
            .0
            .iter()
            .map(|p| (p[0] + p[1] + p[2]) / 3.0)
            .collect()
    }

    /// Move the frame into `to`. Between the source's own encoding and
    /// sRGB: through `src` (the source's profile) and Little CMS's sRGB, in
    /// `f32`. Into and out of the working space: the plan's own moves
    /// (`Plan::source_moves`, the ingest's), or sRGB's analytic one.
    fn move_to(
        frame: &mut Frame,
        to: Held,
        grey: bool,
        src: &Profile,
        plan: &Plan,
        threads: usize,
    ) -> Result<(), PixlError> {
        if frame.space == to {
            return Ok(());
        }
        let srgb = Profile::new_srgb();
        let intent = RenderingIntent::RelativeColorimetric;
        frame.rgb = match (frame.space, to) {
            (Held::SourceEncoding, Held::Srgb) if grey => {
                cms::move_f32(&mean3(&frame.rgb), 1, src, 3, &srgb, threads)?
            }
            (Held::SourceEncoding, Held::Srgb) => {
                cms::move_f32(&frame.rgb, 3, src, 3, &srgb, threads)?
            }
            (Held::Srgb, Held::SourceEncoding) if grey => {
                spread(&cms::move_f32(&frame.rgb, 3, &srgb, 1, src, threads)?)
            }
            (Held::Srgb, Held::SourceEncoding) => {
                cms::move_f32(&frame.rgb, 3, &srgb, 3, src, threads)?
            }
            // A grey frame is one linear channel, shown as three.
            (Held::SourceEncoding, Held::Linear) if grey => {
                let mut one = mean3(&frame.rgb);
                plan.source_moves(src, true)?.1.apply(&mut one, threads)?;
                spread(&one)
            }
            (Held::Linear, Held::SourceEncoding) if grey => {
                let mut one = mean3(&frame.rgb);
                plan.source_moves(src, true)?.0.apply(&mut one, threads)?;
                spread(&one)
            }
            (Held::SourceEncoding, Held::Linear) => {
                let mut rgb = std::mem::take(&mut frame.rgb);
                plan.source_moves(src, false)?.1.apply(&mut rgb, threads)?;
                rgb
            }
            (Held::Linear, Held::SourceEncoding) => {
                let mut rgb = std::mem::take(&mut frame.rgb);
                plan.source_moves(src, false)?.0.apply(&mut rgb, threads)?;
                rgb
            }
            // Three channels both ways, whatever the source has.
            (Held::Srgb, Held::Linear) => {
                let mut rgb = std::mem::take(&mut frame.rgb);
                let known = ColourSpaceRef::Srgb;
                let profile = cms::profile_for(&known)?;
                cms::SpaceMove::out_of_space(Some(&known), &profile, 3, intent, true)?
                    .apply(&mut rgb, threads)?;
                rgb
            }
            (Held::Linear, Held::Srgb) => {
                let mut rgb = std::mem::take(&mut frame.rgb);
                let known = ColourSpaceRef::Srgb;
                let profile = cms::profile_for(&known)?;
                cms::SpaceMove::into_space(Some(&known), &profile, 3, intent, true)?
                    .apply(&mut rgb, threads)?;
                rgb
            }
            _ => unreachable_move()?,
        };
        frame.space = to;
        Ok(())
    }

    fn unreachable_move() -> Result<Vec<f32>, PixlError> {
        Err(PixlError::color(
            "model space",
            "a move between two spaces that are the same",
        ))
    }

    /// Whether a step measures the noise of what it is shown.
    fn measures(step: &Step) -> bool {
        step.conditioning.iter().any(|c| {
            matches!(
                c,
                Conditioning::Channel {
                    value: ConditionValue::MeasuredNoise { .. }
                } | Conditioning::Tensor {
                    value: ConditionValue::MeasuredNoise { .. },
                    ..
                }
            )
        })
    }

    /// `rect` of a `width`-wide buffer of `ch` interleaved channels.
    fn cut(buf: &[f32], width: u32, ch: usize, rect: MaskBounds) -> Vec<f32> {
        crate::framing::crop_rows(buf, ch, width, rect)
    }

    /// BT.709 luma of three-channel samples.
    fn luma(rgb: &[f32]) -> Vec<f32> {
        rgb.as_chunks::<3>()
            .0
            .iter()
            .map(|p| 0.2126 * p[0] + 0.7152 * p[1] + 0.0722 * p[2])
            .collect()
    }

    /// Run the model steps of a chain over `pixels`, in order. `first` is the
    /// index of the first of them in the request, for field names.
    ///
    /// With `region` (a rectangle of the chain's output) only what reaches it
    /// is made, exactly as the whole run makes it:
    /// - each step's tiles are laid on its whole input's grid, and only the
    ///   windows whose weight reaches what the next step reads run
    ///   ([`run_tiled_part`]); planned backwards from `region`
    ///   ([`tiled_reads`]);
    /// - a step that measures the noise (`MeasuredNoise`) measures it on its
    ///   whole input, so the steps before the last such step run whole;
    /// - alpha is carried whole (one channel, resampled or run as the step
    ///   says) and cut at the end;
    /// - everything else in a step works per sample.
    ///
    /// The frame comes back as `region` of the chain's output.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn run_models(
        pixels: Pixels,
        steps: &[EnhanceStep],
        first: usize,
        plan: &Plan,
        threads: usize,
        cancel: Cancel,
        sessions: crate::ai::session::Sessions,
        region: Option<MaskBounds>,
    ) -> Result<(Pixels, Vec<EnhanceStepReport>), PixlError> {
        let runs: Vec<(usize, Step<'_>)> = steps
            .iter()
            .enumerate()
            .filter_map(|(i, s)| step_of(s).map(|st| (first + i, st)))
            .collect();
        let Some((_, first_step)) = runs.first() else {
            return Ok((pixels, Vec::new()));
        };
        let colour_ch = resize::colour_channels(pixels.channels());
        let grey = colour_ch == 1;
        let source_depth = pixels.depth();

        let run = |src: &Profile| {
            // Into the first step's space, from integers or from a float
            // frame (a JPEG reconstruction, in the source's encoding).
            let (mut frame, meta) = match pixels {
                Pixels::Int(img) => {
                    let (colour, alpha) =
                        resize::split_alpha(&img.data, img.channels, img.depth, threads);
                    let alpha = alpha
                        .as_deref()
                        .map(|a| resize::alpha_to_f32(a, img.depth, threads));
                    let (rgb, space) = match first_step.space {
                        ModelSpace::Srgb => (
                            cms::to_srgb_f32(&colour, colour_ch, img.depth, src, threads)?,
                            Held::Srgb,
                        ),
                        // A PixlRgb step moves it on from here.
                        ModelSpace::PixlRgb { .. } => {
                            let v = samples_to_f32(&colour, img.depth, threads);
                            (if grey { spread(&v) } else { v }, Held::SourceEncoding)
                        }
                    };
                    (
                        Frame {
                            width: img.width,
                            height: img.height,
                            rgb,
                            space,
                            alpha,
                        },
                        img.meta,
                    )
                }
                Pixels::Float(f) => (
                    Frame {
                        width: f.width,
                        height: f.height,
                        rgb: if grey { spread(&f.colour) } else { f.colour },
                        space: Held::SourceEncoding,
                        alpha: f.alpha,
                    },
                    f.meta,
                ),
            };

            // Each step's whole input size; and, for a region, from which
            // step on only a part runs, and what part of each step's output
            // that is.
            let mut sizes = Vec::with_capacity(runs.len());
            let mut size = (frame.width, frame.height);
            for (_, step) in &runs {
                sizes.push(size);
                size = (size.0 * step.scale, size.1 * step.scale);
            }
            let part_from = match region {
                Some(_) => runs
                    .iter()
                    .enumerate()
                    .skip(1)
                    .filter(|(_, (_, st))| measures(st))
                    .map(|(k, _)| k)
                    .max()
                    .unwrap_or(0),
                None => runs.len(),
            };
            let mut wants: Vec<Option<MaskBounds>> = vec![None; runs.len()];
            let mut first_reads = None;
            if let Some(r) = region {
                let mut want = r;
                for k in (part_from..runs.len()).rev() {
                    wants[k] = Some(want);
                    want = tiled_reads(sizes[k], runs[k].1.tiling, runs[k].1.scale, want);
                }
                first_reads = Some(want);
            }
            // Where the frame's buffer lies in its step's whole input, once a
            // part is running.
            let mut placed: Option<MaskBounds> = None;

            // Every step's windows, laid out before the first runs, are one
            // total on the token's progress: the colour's (a part's own
            // windows from `part_from` on), and the alpha's where a step runs
            // it through the model (whole, while the frame still has alpha).
            let mut alpha = frame.alpha.is_some();
            let mut planned = 0u64;
            for (k, (_, step)) in runs.iter().enumerate() {
                let whole = MaskBounds {
                    x: 0,
                    y: 0,
                    width: sizes[k].0 * step.scale,
                    height: sizes[k].1 * step.scale,
                };
                let colour = match (region, wants[k]) {
                    (Some(_), Some(want)) => want,
                    _ => whole,
                };
                planned += tiles_of(sizes[k], step.tiling, step.scale, colour);
                if alpha && matches!(step.alpha, Some(AlphaUpscale::Model)) {
                    planned += tiles_of(sizes[k], step.tiling, step.scale, whole);
                }
                // Alpha survives a step that upscales it, or a ×1 Model
                // step that leaves it as it was.
                alpha = alpha && (step.alpha.is_some() || step.scale == 1);
            }
            cancel.plan(planned);
            let cancel = cancel.planned();

            let mut reports = Vec::with_capacity(runs.len());
            for (k, (index, step)) in runs.iter().enumerate() {
                cancel.check("enhance")?;
                let field = format!("enhance[{index}]");
                // `validate` refuses both first; these keep the refusals if
                // it is bypassed.
                let curve = step.space.curve();
                if step.scale != 1 {
                    step.space
                        .encoded_only(&format!("{field}.model_space"), "an upscaler")?;
                }
                if curve.is_some() && measures(step) {
                    return Err(PixlError::invalid(
                        &format!("{field}.conditioning"),
                        "ConditionValue::MeasuredNoise measures display-encoded luma in 0..=1, which a ModelSpace::PixlRgb step is not shown — state the value (ConditionValue::Stated)",
                    ));
                }
                move_to(&mut frame, held_for(step.space), grey, src, plan, threads)?;

                // The step a part starts at measures on its whole input, then
                // keeps only what it reads.
                let mut sigma: Option<f32> = None;
                if k == part_from
                    && let Some(reads) = first_reads
                {
                    if measures(step) {
                        let mut whole = frame.rgb.clone();
                        clamp_unit(&mut whole, threads);
                        sigma = Some(crate::color::denoise::noise_sigma(
                            &luma(&whole),
                            frame.width as usize,
                            frame.height as usize,
                            None,
                            threads,
                        ));
                    }
                    frame.rgb = cut(&frame.rgb, frame.width, 3, reads);
                    (frame.width, frame.height) = (reads.width, reads.height);
                    placed = Some(reads);
                }
                let (w, h) = (frame.width, frame.height);
                let mut shown = frame.rgb.clone();
                // An upscale is a resample: its colour is premultiplied by
                // the alpha it is shown with and divided back by the alpha
                // it comes back with (item 7), the kernel resample's
                // arithmetic, so a transparent pixel's colour never bleeds
                // into the model's answer (and is 0 where alpha is).
                if step.scale > 1
                    && let Some(a) = &frame.alpha
                {
                    let a = match placed {
                        Some(p) => cut(a, sizes[k].0, 1, p),
                        None => a.clone(),
                    };
                    resize::premultiply(&mut shown, &a, 3, threads);
                }
                let input_clipped = match &curve {
                    Some(c) => c.encode_counted(&mut shown, threads),
                    None => clamp_unit(&mut shown, threads),
                };

                // Conditioning, resolved once for the whole frame.
                let mut measure = |shown: &[f32]| -> f32 {
                    *sigma.get_or_insert_with(|| {
                        crate::color::denoise::noise_sigma(
                            &luma(shown),
                            w as usize,
                            h as usize,
                            None,
                            threads,
                        )
                    })
                };
                let mut extras = Extras::default();
                let mut lines = Vec::with_capacity(step.conditioning.len());
                for c in step.conditioning {
                    let (value, how) = match c {
                        Conditioning::Channel { value } | Conditioning::Tensor { value, .. } => {
                            match *value {
                                ConditionValue::Stated { value } => (value, "stated".to_string()),
                                ConditionValue::MeasuredNoise { gain } => {
                                    let s = measure(&shown);
                                    (gain * s, format!("measured σ̂ {s:.5} × {gain}"))
                                }
                            }
                        }
                    };
                    match c {
                        Conditioning::Channel { .. } => {
                            extras.channels.push(value);
                            lines.push(format!("channel {value:.5} ({how})"));
                        }
                        Conditioning::Tensor { name, .. } => {
                            extras.tensors.push((name.clone(), value));
                            lines.push(format!("`{name}` {value:.5} ({how})"));
                        }
                    }
                }

                let scale_field = if step.scale == 1 {
                    field.clone()
                } else {
                    format!("{field}.scale")
                };
                let (mut model, loaded) = ImageModel::load(
                    step.model,
                    &step.space,
                    step.input,
                    step.output,
                    step.tiling,
                    step.scale,
                    &extras,
                    &field,
                    &scale_field,
                    sessions,
                    (cancel, "enhance"),
                )?;
                let started = Instant::now();
                let (answer, tiles) = match (placed, wants[k]) {
                    (Some(placed), Some(want)) => run_tiled_part(
                        &mut model,
                        &shown,
                        TilePart {
                            full: sizes[k],
                            placed,
                            want,
                        },
                        step.tiling,
                        &scale_field,
                        (cancel, "enhance"),
                    )?,
                    _ => run_tiled_with(
                        &mut model,
                        &shown,
                        w,
                        h,
                        step.tiling,
                        &scale_field,
                        (cancel, "enhance"),
                    )?,
                };
                // A PixlRgb step blends in the curve's domain, against what
                // the model was shown; the other spaces against the frame.
                let blends = step.scale == 1 && step.strength < 1.0;
                let shown = (curve.is_some() && blends).then_some(shown);
                // Alpha is the whole step's, whatever part of the colour runs.
                let (aw, ah) = sizes[k];
                let (uw, uh) = (aw * step.scale, ah * step.scale);
                match (frame.alpha.take(), step.alpha) {
                    (Some(a), Some(how)) => {
                        frame.alpha = Some(match how {
                            AlphaUpscale::Model => {
                                let (out, _) = run_tiled_with(
                                    &mut model,
                                    &spread(&a),
                                    aw,
                                    ah,
                                    step.tiling,
                                    &scale_field,
                                    (cancel, "enhance"),
                                )?;
                                mean3(&out)
                            }
                            AlphaUpscale::Resample(kernel) => {
                                resize::resize_alpha(a, aw, ah, uw, uh, kernel, threads)?
                            }
                        });
                    }
                    // A ×1 Model step (`step.alpha` is only ever `None`
                    // there) leaves alpha as it was — taking it without
                    // putting it back dropped the channel for the rest
                    // of the chain.
                    (Some(a), None) => frame.alpha = Some(a),
                    (None, _) => {}
                }
                let model_ms = started.elapsed().as_millis() as u64;
                let output_clamped = model.clamped();
                let non_finite = model.non_finite();
                let scale = model.scale();
                drop(model);

                // What the step was shown, unclipped (under a curve, as the
                // model was shown it), at each output sample: the frame
                // itself, or for a part the answer's rectangle of the buffer
                // it read.
                let before = shown.as_deref().unwrap_or(&frame.rgb);
                let unclipped = match (placed, wants[k]) {
                    (Some(p), Some(want)) if blends => Some(cut(
                        before,
                        p.width,
                        3,
                        MaskBounds {
                            x: want.x - p.x,
                            y: want.y - p.y,
                            ..want
                        },
                    )),
                    _ => None,
                };
                let blended = if blends {
                    let s = step.strength;
                    let source = unclipped.as_deref().unwrap_or(before);
                    let mut out = answer;
                    crate::par::for_each_run(&mut out, 1, threads, |at, run| {
                        for (k, m) in run.iter_mut().enumerate() {
                            let x = source[at + k];
                            *m = x + s * (*m - x);
                        }
                    });
                    out
                } else {
                    answer
                };
                drop(shown);
                frame.rgb = blended;
                // Back out of the curve: the frame is linear again.
                if let Some(c) = &curve {
                    c.decode_all(&mut frame.rgb, threads);
                }
                // The upscale's premultiply, undone by the alpha it came
                // back with (whole, or the part this buffer is).
                if step.scale > 1
                    && let Some(a) = &frame.alpha
                {
                    let a = match wants[k] {
                        Some(want) if placed.is_some() => cut(a, uw, 1, want),
                        _ => a.clone(),
                    };
                    resize::unpremultiply(&mut frame.rgb, &a, 3, threads);
                }
                match wants[k] {
                    Some(want) if placed.is_some() => {
                        (frame.width, frame.height) = (want.width, want.height);
                        placed = Some(want);
                    }
                    _ => (frame.width, frame.height) = (uw, uh),
                }

                let report = ModelStepReport {
                    model: loaded.ran,
                    model_space: step.space.describe(),
                    scale: scale as u8,
                    tiles,
                    model_load_ms: loaded.load_ms,
                    session_wait_ms: loaded.wait_ms,
                    model_ms,
                    input_clipped,
                    output_clamped,
                    non_finite,
                    strength: step.strength,
                    conditioning: lines,
                    grey_as_rgb: grey,
                    alpha: step.alpha.filter(|_| frame.alpha.is_some()),
                };
                reports.push(if step.scale == 1 {
                    EnhanceStepReport::Model(report)
                } else {
                    EnhanceStepReport::Upscale(report)
                });
            }

            // Back to the source's own encoding (the frame's description).
            move_to(&mut frame, Held::SourceEncoding, grey, src, plan, threads)?;
            let colour = if grey { mean3(&frame.rgb) } else { frame.rgb };
            // The whole alpha, cut to the region the colour was made for.
            if let (Some(r), Some(a)) = (region, frame.alpha.as_mut()) {
                *a = cut(a, size.0, 1, r);
            }
            Ok((
                Pixels::Float(FloatFrame {
                    width: frame.width,
                    height: frame.height,
                    colour_ch,
                    colour,
                    alpha: frame.alpha,
                    source_depth,
                    meta,
                }),
                reports,
            ))
        };
        plan.with_source_profile(grey, run)
    }
}
