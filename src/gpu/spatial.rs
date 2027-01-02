//! The grade's ops that read past a pixel, or that leave the stage for ICtCp,
//! as steps of a `Program` (`spatial.wgsl`, `smoothing.wgsl`): each the CPU
//! function it names, its planes the rectangle's, laid out from 0 in the
//! program's scratch.

use std::any::Any;
use std::sync::{Arc, OnceLock};

use sha2::{Digest, Sha256};

use super::dehaze::{self, box_mean, guided};
use super::effects::Tones;
use super::kernels::GpuCx;
use super::plan::{COUNTED, Place, Planner, primary_fields};
use super::{
    Kernel, Read, Scratchpad, Step, Then, UPRIGHT, blocked, read_held, tone_words, with_count,
};
use crate::color::denoise::{self, Curves};
use crate::color::detail::{self, CLARITY_EPSILON, DEHAZE_KNEE, SHARPEN_MASK_SIGMA};
use crate::color::effects::defringe_line;
use crate::color::glow;
use crate::color::grade::{
    Bloom, BloomSource, Defringe, Denoise, Grade, GradeOp, Halation, HslKey, KeyBand,
    LocalContrast, MotionBlur, Primary, Sharpen, Tone,
};
use crate::color::grade_run::{
    PlannedOp, StagePlan, denoise_line, denoise_measures, held_denoise, qualifier_line, with_tones,
};
use crate::color::perceptual::DeviceBands;
use crate::color::smoothing::{self, Parts, Ran};
use crate::error::PixlError;
use crate::framing::Window;
use crate::graph::{NodeKey, RenderCache, json_strings};

/// Every channel, as `plane_mix` names it.
const EVERY: u32 = 3;

fn bits(v: &[f32]) -> impl Iterator<Item = u32> + '_ {
    v.iter().map(|v| v.to_bits())
}

/// `head` then `tail`, a kernel's words.
fn words(head: &[u32], tail: impl IntoIterator<Item = u32>) -> Vec<u32> {
    head.iter().copied().chain(tail).collect()
}

fn band(b: &Option<KeyBand>) -> [f32; 4] {
    match b {
        Some(b) => [1.0, b.centre, b.width, b.softness],
        None => [0.0; 4],
    }
}

/// `src` under a mirrored kernel both ways into `dst` through `tmp`, its taps
/// `hole` samples apart.
fn blur(
    steps: &mut Vec<Step>,
    window: &Window,
    [src, tmp, dst]: [u32; 3],
    kernel: &[f32],
    hole: u32,
) -> Result<(), PixlError> {
    let (w, h) = (window.width, window.height);
    let threads = blocked([w, h], UPRIGHT, "ops")?;
    for (src, dst, down) in [(src, tmp, 0), (tmp, dst, 1)] {
        steps.push(Step {
            kernel: Kernel::PlaneBlur,
            words: words(
                &[threads, src, dst, w, h, down, hole, kernel.len() as u32 / 2],
                bits(kernel),
            ),
        });
    }
    Ok(())
}

/// `detail::blurred`'s table of weights at `sigma`.
pub(super) fn gaussian(sigma: f32) -> Vec<f32> {
    detail::gaussian_kernel_f64(sigma)
        .iter()
        .map(|v| *v as f32)
        .collect()
}

/// `gain · [P, Q]` into `dst`, over `n` pixels.
fn plane_sum(n: u32, p: u32, q: u32, dst: u32, gain: [f32; 2]) -> Step {
    Step {
        kernel: Kernel::PlaneSum,
        words: words(&[n, p, q, dst], bits(&gain)),
    }
}

/// The à trous bands of the plane in `a`, `next` its blur's place and `tmp`
/// the blur's row pass: each level blurred, then `band`'s step of the level,
/// the plane and its blur.
fn bands(
    steps: &mut Vec<Step>,
    window: &Window,
    [a, next, tmp]: [u32; 3],
    levels: usize,
    mut band: impl FnMut(usize, u32, u32) -> Step,
) -> Result<(), PixlError> {
    let (mut from, mut to) = (a, next);
    for level in 0..levels {
        blur(steps, window, [from, tmp, to], &denoise::B3, 1 << level)?;
        steps.push(band(level, from, to));
        std::mem::swap(&mut from, &mut to);
    }
    Ok(())
}

/// The device's half of measuring `d`'s noise over `window`, on five planes
/// of the rectangle: the steps that leave in `words` what
/// [`denoise::curves_of`] reads, and how many words that is.
fn measured(
    d: &Denoise,
    levels: usize,
    window: &Window,
    luma: [f32; 3],
) -> Result<(Vec<Step>, u32), PixlError> {
    let n = window.width * window.height;
    let [l, a, next, tmp, key] = std::array::from_fn(|k| k as u32 * n);
    let (w, h) = (window.width as usize, window.height as usize);
    let grid = denoise::Tiling::of(w, h);
    // Past a GPU word only on a frame whose planes are refused first.
    let [count, tw, th, cols] = [grid.count, grid.tile.0, grid.tile.1, grid.cols].map(|v| v as u32);
    let stat = |kernel: Kernel, threads: u32, a: u32, b: u32, at: u32| Step {
        kernel,
        words: vec![threads, a, b, at, window.width, window.height, tw, th, cols],
    };
    let mut steps = vec![Step {
        kernel: Kernel::DehazeLuma,
        words: words(&[n, l], bits(&luma)),
    }];
    let (_, chroma) = denoise::chroma_planes(luma);
    let mut at = 0;
    for (p, wanted) in [d.luminance > 0.0, d.colour > 0.0, d.colour > 0.0]
        .into_iter()
        .enumerate()
    {
        if !wanted {
            continue;
        }
        // The plane into `a`, as the CPU builds it, and its key.
        let keyed = match p.checked_sub(1) {
            None => {
                steps.push(plane_sum(n, l, l, a, [1.0, 0.0]));
                l
            }
            Some(c) => {
                steps.push(Step {
                    kernel: Kernel::ChannelPlane,
                    words: vec![n, key, chroma[c] as u32],
                });
                steps.push(plane_sum(n, key, l, a, [1.0, -1.0]));
                key
            }
        };
        steps.push(stat(Kernel::NoiseMean, count, keyed, 0, at));
        at += count;
        bands(&mut steps, window, [a, next, tmp], levels, |_, from, to| {
            let step = stat(Kernel::NoiseMedian, count * 256, from, to, at);
            at += count;
            step
        })?;
    }
    Ok((steps, at))
}

/// Whether `ops`, or a group among them, holds an op that `is` picks.
pub(super) fn holds(ops: &[GradeOp], is: fn(&GradeOp) -> bool) -> bool {
    ops.iter()
        .any(|op| is(op) || matches!(op, GradeOp::Masked { ops, .. } if holds(ops, is)))
}

/// Where a device's noise estimates are kept for a node of `grade`: the
/// caller's cache, and a digest of the picture (the input's key) and of the
/// grade with what it names outside itself. A grade with one Denoise leaves
/// that op's strengths and details out of the digest (the noise is measured
/// before them, so dragging them reads nothing back); with more, each is part
/// of what the ones after it are measured on. `None` without a cache, without
/// a Denoise, or when the node has another picture input than the graded one
/// (the key is then not known to be the graded picture's).
pub(super) fn estimates<'a>(
    cx: &GpuCx<'a>,
    grade: &Grade,
) -> Result<Option<(&'a RenderCache, [u8; 32])>, PixlError> {
    fn is_denoise(op: &GradeOp) -> bool {
        matches!(op, GradeOp::Denoise(_))
    }
    fn denoises<'g>(ops: &'g mut [GradeOp], found: &mut Vec<&'g mut Denoise>) {
        for op in ops {
            if let GradeOp::Denoise(d) = op {
                found.push(d);
            } else if let GradeOp::Masked { ops, .. } = op {
                denoises(ops, found);
            }
        }
    }
    let Some((cache, source)) = cx.kept.filter(|_| cx.inputs.len() == 1) else {
        return Ok(None);
    };
    let mut stages = grade.layers.iter().flat_map(|l| &l.stages);
    if !stages.any(|s| holds(&s.ops, is_denoise)) {
        return Ok(None);
    }
    let mut grade = grade.clone();
    let mut found = Vec::new();
    for stage in grade.layers.iter_mut().flat_map(|l| &mut l.stages) {
        denoises(&mut stage.ops, &mut found);
    }
    if let [d] = found.as_mut_slice() {
        **d = Denoise {
            luminance: 0.0,
            luminance_detail: 0.0,
            colour: 0.0,
            colour_detail: 0.0,
            reach: d.reach,
        };
    }
    let json = serde_json::to_vec(&grade)
        .map_err(|e| PixlError::invariant(cx.field, format!("the grade as JSON: {e}")))?;
    let outside = cache.outside(&json_strings(&json), cx.plan.resources);
    let mut h = Sha256::new();
    for part in [&source.0[..], &json, &outside, &cx.session.id.to_le_bytes()] {
        h.update((part.len() as u64).to_le_bytes());
        h.update(part);
    }
    Ok(Some((cache, h.finalize().into())))
}

/// The value a render cache holds under `key`, filled by the first render that
/// makes it and empty until then; `bytes` is what it will take.
pub(super) fn slot<T: Any + Send + Sync>(
    cache: &RenderCache,
    key: NodeKey,
    bytes: usize,
) -> Arc<OnceLock<T>> {
    let there = cache
        .state(&key)
        .and_then(|s| s.downcast::<OnceLock<T>>().ok());
    there.unwrap_or_else(|| {
        let slot = Arc::new(OnceLock::new());
        cache.put_state(key, slot.clone(), bytes);
        slot
    })
}

/// Denoise over `window` with its noise known (`denoise::denoise_pixels`), on
/// six planes of the rectangle.
fn denoised(
    d: &Denoise,
    curves: &Curves,
    levels: usize,
    window: &Window,
    luma: [f32; 3],
) -> Result<Vec<Step>, PixlError> {
    let n = window.width * window.height;
    let [l, a, next, tmp, key, sum] = std::array::from_fn(|k| k as u32 * n);
    let mut steps = vec![Step {
        kernel: Kernel::DehazeLuma,
        words: words(&[n, l], bits(&luma)),
    }];
    let mix = |plane: u32, channel: u32, keep: f32, gain: f32| Step {
        kernel: Kernel::PlaneMix,
        words: words(&[n, plane, channel], bits(&[keep, gain, 0.0])),
    };
    // The plane in `a`, keyed by the one in `key`, shrunk into `sum`.
    let shrink =
        |steps: &mut Vec<Step>, curve: &denoise::Curve, detail: f32| -> Result<(), PixlError> {
            let taps = 2 * denoise::KEY_RADIUS + 1;
            blur(
                steps,
                window,
                [key, tmp, key],
                &vec![1.0 / taps as f32; taps],
                1,
            )?;
            let (at, amplitude, shape) = curve.thresholds();
            let factor = Denoise::threshold_factor(detail);
            bands(steps, window, [a, next, tmp], levels, |level, from, to| {
                Step {
                    kernel: Kernel::NoiseBand,
                    words: words(
                        &[
                            n,
                            from,
                            to,
                            key,
                            sum,
                            (factor * shape[level]).to_bits(),
                            u32::from(level == 0),
                            u32::from(level + 1 == levels),
                            at.len() as u32,
                        ],
                        bits(at).chain(bits(amplitude)),
                    ),
                }
            })
        };
    let [of_luma, of_chroma @ ..] = curves;
    let (derived, planes) = denoise::chroma_planes(luma);
    if d.colour > 0.0 {
        let amount = d.colour.min(1.0);
        for (i, curve) in planes.iter().zip(of_chroma) {
            let Some(curve) = curve else { continue };
            let i = *i as u32;
            steps.push(Step {
                kernel: Kernel::ChannelPlane,
                words: vec![n, key, i],
            });
            steps.push(plane_sum(n, key, l, a, [1.0, -1.0]));
            shrink(&mut steps, curve, d.colour_detail)?;
            steps.push(mix(sum, i, 1.0 - amount, amount));
            steps.push(mix(l, i, 1.0, amount));
        }
        let [a, b] = planes;
        steps.push(Step {
            kernel: Kernel::DerivedChannel,
            words: words(
                &[n, l, derived as u32, a as u32, b as u32],
                bits(&[luma[a] / luma[derived], luma[b] / luma[derived]]),
            ),
        });
    }
    if let (true, Some(curve)) = (d.luminance > 0.0, of_luma) {
        let amount = d.luminance.min(1.0);
        for dst in [a, key] {
            steps.push(plane_sum(n, l, l, dst, [1.0, 0.0]));
        }
        shrink(&mut steps, curve, d.luminance_detail)?;
        steps.push(mix(sum, EVERY, 1.0, amount));
        steps.push(mix(l, EVERY, 1.0, -amount));
    }
    Ok(steps)
}

impl Planner<'_> {
    /// `planes` of the scratch for this op.
    fn room(&mut self, planes: u64) -> Result<(), PixlError> {
        if planes > u64::from(u32::MAX) {
            return Err(PixlError::invalid(
                "region",
                "the op's planes on this rectangle are past what a GPU word addresses; render a smaller frame",
            ));
        }
        self.program.planes = self.program.planes.max(planes);
        Ok(())
    }

    fn frame(&self) -> (usize, usize) {
        (self.window.width as usize, self.window.height as usize)
    }

    /// The first `K` planes of the rectangle, with `more` words after them.
    fn planes<const K: usize>(&mut self, more: u64) -> Result<[u32; K], PixlError> {
        self.room(K as u64 * u64::from(self.pixels) + more)?;
        Ok(std::array::from_fn(|k| k as u32 * self.pixels))
    }

    fn luma_plane(&mut self, dst: u32, luma: [f32; 3]) {
        self.push(Kernel::DehazeLuma, words(&[self.pixels, dst], bits(&luma)));
    }

    fn channel_plane(&mut self, dst: u32, channel: u32) {
        self.push(Kernel::ChannelPlane, vec![self.pixels, dst, channel]);
    }

    /// `keep · v + gain · plane + add` on `channel`.
    fn mix(&mut self, plane: u32, channel: u32, [keep, gain, add]: [f32; 3]) {
        self.push(
            Kernel::PlaneMix,
            words(&[self.pixels, plane, channel], bits(&[keep, gain, add])),
        );
    }

    fn edge_ramp(&mut self, src: u32, dst: u32, steps: [f32; 2]) {
        let head = [self.pixels, src, dst, self.window.width, self.window.height];
        self.push(Kernel::EdgeRamp, words(&head, bits(&steps)));
    }

    /// The plane at 0 under a glow's three box means.
    fn spread(&mut self, r: usize) {
        let size = self.frame();
        for _ in 0..3 {
            box_mean(&mut self.program.steps, 0, self.pixels, size, r, 0, 1);
        }
    }

    pub(super) fn tone_on_guided(
        &mut self,
        t: &Tone,
        r: usize,
        eps: f32,
        luma: [f32; 3],
        field: &str,
    ) -> Result<String, PixlError> {
        dehaze::counts(r, self.window, field)?;
        let [l, base] = self.planes(dehaze::guided_planes(r, self.window))?;
        for plane in [l, base] {
            self.luma_plane(plane, luma);
        }
        guided(
            &mut self.program.steps,
            self.window,
            l,
            base,
            2 * self.pixels,
            r,
            eps,
        );
        let words = tone_words(self.pixels, t, luma, Some(base))?;
        self.push(Kernel::Tone, words);
        Ok(format!(
            "tone: highlights {:+.2}, shadows {:+.2}, whites {:+.2}, blacks {:+.2}; weights from a guided base (radius {r} px, ε {eps:.4})",
            t.highlights, t.shadows, t.whites, t.blacks
        ))
    }

    /// A qualifier's key, blurred, in the scratch's first plane.
    fn key_plane(&mut self, key: &HslKey, luma: [f32; 3]) -> Result<u32, PixlError> {
        let r = key.blur_radius as usize;
        dehaze::counts(r.max(1), self.window, "key.blur")?;
        let [k, scratch] = self.planes(0)?;
        self.push(
            Kernel::QualifierKey,
            words(
                &[self.pixels, k, u32::from(key.invert)],
                bits(&luma).chain(bits(
                    [band(&key.hue), band(&key.saturation), band(&key.luma)].as_flattened(),
                )),
            ),
        );
        // Zeros past the frame's own edges, the taps there are where a
        // region stops short of them.
        let v = self.window;
        let zeros = [
            (v.x == 0, dehaze::LEFT),
            (v.x + v.width >= v.frame_width, dehaze::RIGHT),
            (v.y == 0, dehaze::TOP),
            (v.y + v.height >= v.frame_height, dehaze::BOTTOM),
        ]
        .into_iter()
        .filter(|(on, _)| *on)
        .fold(0, |z, (_, side)| z | side);
        let size = self.frame();
        for _ in 0..if r > 0 { 3 } else { 0 } {
            box_mean(&mut self.program.steps, k, scratch, size, r, zeros, 1);
        }
        Ok(k)
    }

    /// The key itself in every channel of the picture (a probe's plane).
    pub(super) fn shown_key(&mut self, key: &HslKey, luma: [f32; 3]) -> Result<(), PixlError> {
        let k = self.key_plane(key, luma)?;
        self.mix(k, EVERY, [0.0, 1.0, 0.0]);
        Ok(())
    }

    pub(super) fn qualifier(
        &mut self,
        key: &HslKey,
        correction: &Primary,
        luma: [f32; 3],
        place: Place,
        line: usize,
    ) -> Result<String, PixlError> {
        let k = self.key_plane(key, luma)?;
        let (keyed, corrected, pixels) = (*key, *correction, self.pixels);
        let counter = self.count((place.0, place.1, line), move |[n]| {
            qualifier_line(&keyed, &corrected, n as f32 / pixels.max(1) as f32)
        });
        let primary = match correction.is_identity() {
            true => Vec::new(),
            false => with_count(self.pixels, primary_fields(correction, luma))?,
        };
        let on = u32::from(!primary.is_empty());
        self.push(
            Kernel::Qualified,
            words(&[self.pixels, k, counter, on], primary),
        );
        Ok(COUNTED.to_string())
    }

    /// PerceptualHsl or Density, `line` its report with the pixels it left.
    pub(super) fn ictcp(
        &mut self,
        b: DeviceBands,
        stage: &StagePlan,
        (place, at): (Place, usize),
        line: impl FnOnce(u64) -> String + Send + 'static,
    ) -> Result<(), PixlError> {
        let [enter, leave] = stage.device_moves().ok_or_else(|| {
            PixlError::invariant("grade (gpu)", "a stage with no kernel was planned")
        })?;
        let counter = self.count((place.0, place.1, at), move |[n]| line(n));
        self.push(
            Kernel::IctcpBands,
            words(
                &[self.pixels, counter, u32::from(b.linear)],
                bits(&b.numbers).chain(leave.words()).chain(enter.words()),
            ),
        );
        Ok(())
    }

    pub(super) fn sharpen(&mut self, s: &Sharpen, luma: [f32; 3]) -> Result<String, PixlError> {
        if s.amount == 0.0 {
            return Ok("sharpen: amount 0.00, nothing to do".to_string());
        }
        let [l, tmp, blurred, smooth] = self.planes(0)?;
        let (limit, ramp) = detail::sharpen_limits(s);
        let (window, steps) = (self.window, &mut self.program.steps);
        steps.push(Step {
            kernel: Kernel::DehazeLuma,
            words: words(&[self.pixels, l], bits(&luma)),
        });
        blur(steps, window, [l, tmp, blurred], &gaussian(s.radius), 1)?;
        let masked = s.masking > 0.0;
        if masked {
            blur(
                steps,
                window,
                [l, tmp, smooth],
                &gaussian(SHARPEN_MASK_SIGMA),
                1,
            )?;
            self.edge_ramp(smooth, tmp, ramp);
        }
        self.push(
            Kernel::SharpenAdd,
            words(
                &[self.pixels, l, blurred, tmp, u32::from(masked)],
                bits(&[s.amount, limit]),
            ),
        );
        Ok(detail::sharpen_line(s))
    }

    pub(super) fn local_contrast(
        &mut self,
        lc: &LocalContrast,
        stage: &StagePlan,
        field: &str,
    ) -> Result<String, PixlError> {
        if lc.amount == 0.0 {
            return Ok("local contrast: amount 0.00, nothing to do".to_string());
        }
        let r = detail::frame_radius(lc.radius, self.window);
        dehaze::counts(r, self.window, field)?;
        // The guided filter of the luma by itself: its mean and its square's,
        // then the coefficients in their place, averaged again.
        let [l, mean, square, scratch] = self.planes(0)?;
        for plane in [l, mean] {
            self.luma_plane(plane, stage.luma);
        }
        let n = self.pixels;
        self.push(Kernel::CoarseProducts, vec![n, l, l, square, square]);
        let size = self.frame();
        let average = |steps: &mut Vec<Step>| {
            for plane in [mean, square] {
                box_mean(steps, plane, scratch, size, r, 0, 1);
            }
        };
        average(&mut self.program.steps);
        self.push(
            Kernel::CoarseAb,
            vec![n, mean, mean, square, square, CLARITY_EPSILON.to_bits()],
        );
        average(&mut self.program.steps);
        let tones = Tones::of(stage, true)?;
        self.push(
            Kernel::LocalContrast,
            words(
                &[n, l, square, mean],
                bits(&[lc.amount, lc.midtones]).chain(tones.words),
            ),
        );
        Ok(with_tones(
            detail::local_contrast_line(lc, self.window),
            stage,
            tones.read,
        ))
    }

    pub(super) fn halation(
        &mut self,
        op: &Halation,
        colour: [f32; 3],
        stage: &StagePlan,
        field: &str,
    ) -> Result<String, PixlError> {
        let line = |what: &str| glow::halation_line(op, colour, self.window, what);
        let add = colour.map(|c| op.amount * c);
        if op.amount == 0.0 || add.iter().all(|a| *a == 0.0) {
            return Ok(line("; nothing to add"));
        }
        let line = line("");
        let r = glow::box_radius(op.radius, self.window.shorter_side());
        dehaze::counts(r, self.window, field)?;
        let [light, _] = self.planes(0)?;
        let read = self.glow_knee(light, 0, [op.threshold, op.softness], stage)?;
        self.spread(r);
        for (c, a) in add.into_iter().enumerate() {
            self.mix(light, c as u32, [1.0, a, 0.0]);
        }
        Ok(with_tones(line, stage, read))
    }

    /// What a glow spreads into `dst` (`knee_only` 1 the knee alone); whether
    /// it read its tones on PQ's scale.
    fn glow_knee(
        &mut self,
        dst: u32,
        knee_only: u32,
        [threshold, softness]: [f32; 2],
        stage: &StagePlan,
    ) -> Result<bool, PixlError> {
        let tones = Tones::of(stage, true)?;
        self.push(
            Kernel::GlowKnee,
            words(
                &[self.pixels, dst, knee_only],
                bits(&[threshold, threshold + softness])
                    .chain(bits(&stage.luma))
                    .chain(tones.words),
            ),
        );
        Ok(tones.read)
    }

    pub(super) fn bloom(
        &mut self,
        op: &Bloom,
        colour: [f32; 3],
        stage: &StagePlan,
        field: &str,
    ) -> Result<String, PixlError> {
        let line = glow::bloom_line(op, colour, self.window);
        if op.amount == 0.0 {
            return Ok(format!("{line}; amount 0, nothing to do"));
        }
        let r = glow::box_radius(op.radius, self.window.shorter_side());
        dehaze::counts(r, self.window, field)?;
        let [light, _, knee] = self.planes(0)?;
        let (keep, read) = match op.source {
            BloomSource::All => (1.0 - op.amount, None),
            BloomSource::Highlights {
                threshold,
                softness,
            } => (
                1.0,
                Some(self.glow_knee(knee, 1, [threshold, softness], stage)?),
            ),
        };
        for (c, tint) in (0..).zip(colour) {
            match read {
                None => self.channel_plane(light, c),
                Some(_) => self.push(Kernel::KneeChannel, vec![self.pixels, light, knee, c]),
            }
            self.spread(r);
            self.mix(light, c, [keep, op.amount * tint, 0.0]);
        }
        Ok(with_tones(line, stage, read.unwrap_or(false)))
    }

    /// Every channel mixed with its Gaussian blur, `keep · v + gain · blur +
    /// add`: the rows of all three into interleaved planes, then the columns
    /// of those back into the picture, two passes for the three.
    pub(super) fn blur_picture(&mut self, sigma: f32, by: [f32; 3]) -> Result<(), PixlError> {
        let [tmp, _, _] = self.planes(0)?;
        let kernel = gaussian(sigma);
        let (w, h) = (self.window.width, self.window.height);
        for (pass, threads) in [
            (Kernel::PictureAcross, self.pixels),
            (Kernel::PictureDown, blocked([w, h], UPRIGHT, "ops")?),
        ] {
            let head = [threads, tmp, w, h, kernel.len() as u32 / 2];
            self.push(pass, words(&head, bits(&by).chain(bits(&kernel))));
        }
        Ok(())
    }

    pub(super) fn motion_blur(&mut self, m: &MotionBlur) -> Result<String, PixlError> {
        let planes: [u32; 3] = self.planes(0)?;
        for (c, plane) in (0..).zip(planes) {
            self.channel_plane(plane, c);
        }
        let taps = detail::motion_taps(m);
        let theta = f64::from(m.angle_degrees.rem_euclid(360.0)).to_radians();
        let (first, step) = match taps {
            1 => (0.0, 0.0),
            n => (-m.distance / 2.0, m.distance / (n - 1) as f32),
        };
        self.push(
            Kernel::MotionBlur,
            words(
                &[
                    self.pixels,
                    0,
                    self.window.width,
                    self.window.height,
                    taps as u32,
                ],
                bits(&[theta.cos() as f32, theta.sin() as f32, first, step]),
            ),
        );
        Ok(detail::motion_blur_line(m))
    }

    pub(super) fn defringe(
        &mut self,
        d: &Defringe,
        sigma: f32,
        luma: [f32; 3],
        (place, line): (Place, usize),
    ) -> Result<String, PixlError> {
        if d.is_identity() {
            return Ok("defringe: amounts 0, nothing to do".to_string());
        }
        let [l, tmp, smooth] = self.planes(0)?;
        self.luma_plane(l, luma);
        blur(
            &mut self.program.steps,
            self.window,
            [l, tmp, smooth],
            &gaussian(sigma),
            1,
        )?;
        let norm = (2.0 * std::f32::consts::PI).sqrt() * sigma;
        self.edge_ramp(smooth, tmp, [d.edges.low / norm, d.edges.high / norm]);
        let op = *d;
        let counter = self.count((place.0, place.1, line), move |[n]| {
            defringe_line(&op, sigma, n)
        });
        let fringes = [&d.purple, &d.green].map(|f| {
            let [on, centre, width, softness] = band(&Some(f.hue));
            [f.amount, on, centre, width, softness]
        });
        self.push(
            Kernel::Defringe,
            words(
                &[self.pixels, l, tmp, counter],
                bits(fringes.as_flattened()),
            ),
        );
        Ok(COUNTED.to_string())
    }

    /// Denoise, its noise held, kept from an earlier render of the same
    /// picture, or measured: the device takes each tile's statistics, which
    /// are read back and chosen from by the CPU's own code.
    pub(super) fn denoise(
        &mut self,
        d: &Denoise,
        luma: [f32; 3],
        field: &str,
        at: (usize, usize, usize),
    ) -> Result<String, PixlError> {
        let window = *self.window;
        let frame = (window.frame_width, window.frame_height);
        let levels = denoise::levels(d.reach, frame.0 as usize, frame.1 as usize);
        if denoise_measures(d).is_none() {
            return Ok(denoise_line(d, levels, &[None, None, None]));
        }
        let _: [u32; 6] = self.planes(0)?;
        if let Some(h) = self.held.given {
            let curves = held_denoise(h, field, frame, levels, d, 3)?;
            self.program
                .steps
                .extend(denoised(d, curves, levels, &window, luma)?);
            return Ok(denoise_line(d, levels, curves));
        }
        let size = (window.width as usize, window.height as usize);
        // Filled by the first render that measures it; empty until then.
        let kept = self.held.estimates.map(|(cache, seen)| {
            let planes = [d.luminance > 0.0, d.colour > 0.0];
            let of = format!(
                "{field} {window:?} {levels} {:?} {planes:?}",
                luma.map(f32::to_bits)
            );
            let key = NodeKey(
                Sha256::new()
                    .chain_update(b"denoise estimate")
                    .chain_update(seen)
                    .chain_update(of)
                    .finalize()
                    .into(),
            );
            // At most: three planes' indices of the flat tiles and their few
            // numbers.
            let bytes = 3 * (8 * denoise::Tiling::of(size.0, size.1).count + 1024);
            slot::<Curves>(cache, key, bytes)
        });
        if let Some(curves) = kept.as_deref().and_then(OnceLock::get) {
            self.program
                .steps
                .extend(denoised(d, curves, levels, &window, luma)?);
            return Ok(denoise_line(d, levels, curves));
        }
        let (steps, len) = measured(d, levels, &window, luma)?;
        self.program.steps.extend(steps);
        self.program.words = self.program.words.max(u64::from(len));
        let (d, path, made) = (*d, field.to_string(), self.held.made.clone());
        self.program.reads.push(Read {
            before: self.program.steps.len(),
            from: Scratchpad::Words,
            at: 0,
            len: u64::from(len),
            op: Some(at),
            then: Box::new(move |got| {
                read_held(got, u64::from(len), &path)?;
                let curves = denoise::curves_of(got, size, levels, &d);
                if let Some(slot) = kept {
                    slot.get_or_init(|| curves.clone());
                }
                let then = Then::Steps {
                    steps: denoised(&d, &curves, levels, &window, luma)?,
                    line: Some(denoise_line(&d, levels, &curves)),
                };
                if (window.width, window.height) == frame {
                    made.lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .push(crate::held::HeldEntry {
                            path,
                            frame,
                            value: crate::held::Held::Denoise {
                                levels,
                                curves: Box::new(curves),
                            },
                        });
                }
                Ok(then)
            }),
        });
        Ok(
            "denoise: its noise measured at a readback (this line is replaced when it is)"
                .to_string(),
        )
    }

    /// The change `op` makes, smoothed (`grade_run`'s `Smoothed` arm). The op
    /// runs on the scratch's first planes; what the smoothing keeps stands
    /// past them. An op at its identity plans nothing, and nothing is
    /// smoothed.
    pub(super) fn smoothed(
        &mut self,
        op: &PlannedOp,
        plan: &smoothing::Plan,
        stage: &StagePlan,
        field: &str,
        place: Place,
        lines: &mut Vec<String>,
    ) -> Result<(), PixlError> {
        let mut inner = Planner::new(self.window, self.held)?;
        inner.program.counters = self.program.counters;
        inner.op(op, stage, field, place, lines)?;
        if inner.program.steps.is_empty() && inner.program.reads.is_empty() {
            return Ok(());
        }
        let (n, luma, window, r) = (self.pixels, stage.luma, self.window, plan.radius_px);
        dehaze::counts(r, window, &format!("{field}.smoothing"))?;
        let (lw, lh) = dehaze::cells(r, window);
        let cells = (lw * lh) as u64;
        let past = inner.program.planes;
        let means = dehaze::guided_planes(r, window);
        self.room(past + 8 * u64::from(n) + 4 * cells + means)?;
        let (past, cells) = (past as u32, cells as u32);
        let plane = |k: u32| past + k * n;
        let (input, scratch) = (plane(0), plane(8) + 4 * cells);
        for c in 0..3 {
            self.channel_plane(input + c * n, c);
        }
        let ran = *plan;
        let counted = move |[floored, moved, signed, near, held]: [u64; 5]| {
            smoothing::describe(
                &ran,
                &Ran {
                    floored,
                    moved,
                    signed,
                    near,
                    held,
                    pixels: u64::from(n),
                },
            )
        };
        let at = (place.0, place.1, lines.len());
        lines.push(COUNTED.to_string());
        match plan.parts {
            // The op decides on a copy whose chroma is smoothed; its change to
            // the copy goes onto the input.
            Parts::Decision => {
                let (copy, base, guide) = (plane(3), plane(6), plane(7));
                self.push(Kernel::SignedLuma, words(&[n, base], bits(&luma)));
                for c in 0..3 {
                    let chroma = copy + c * n;
                    for dst in [chroma, guide] {
                        self.push(
                            Kernel::PlaneSum,
                            words(&[n, input + c * n, base, dst], bits(&[1.0, -1.0])),
                        );
                    }
                    let steps = &mut self.program.steps;
                    guided(steps, window, guide, chroma, scratch, r, plan.eps_decision);
                    self.mix(chroma, c, [0.0, 1.0, 0.0]);
                    self.mix(base, c, [1.0, 1.0, 0.0]);
                    self.channel_plane(chroma, c);
                }
                self.append(inner.program);
                let counters = self.count(at, counted);
                self.push(
                    Kernel::SmoothTransfer,
                    words(&[n, copy, input, counters], bits(&luma)),
                );
            }
            Parts::LuminanceAndChroma | Parts::Chroma => {
                let hold = plan.parts == Parts::LuminanceAndChroma;
                let (shown, gain, rest) = (plane(3), plane(4), plane(5));
                self.append(inner.program);
                let counters = self.count(at, counted);
                self.push(
                    Kernel::SmoothField,
                    words(
                        &[n, input, shown, gain, rest, u32::from(!hold), counters],
                        bits(&luma),
                    ),
                );
                let (s, coarse) = detail::fast_guided_geometry(r);
                let (across, down) = dehaze::cells(r, window);
                let (s, across, down) = (s as u32, across as u32, down as u32);
                let (cx0, cy0) = (window.x / s, window.y / s);
                let [lo, hi, row_lo, row_hi] = std::array::from_fn(|k| plane(8) + k as u32 * cells);
                let steps = &mut self.program.steps;
                if hold {
                    // The gain's range over what the filter reads, before the
                    // filter writes over it.
                    steps.push(Step {
                        kernel: Kernel::CellRange,
                        words: vec![
                            cells,
                            across,
                            cx0,
                            cy0,
                            window.x,
                            window.y,
                            window.width,
                            window.height,
                            s,
                            gain,
                            lo,
                            hi,
                        ],
                    });
                    let reach = 2 * coarse as u32 + 1;
                    for ([lo, hi, to_lo, to_hi], axis) in
                        [([lo, hi, row_lo, row_hi], 0), ([row_lo, row_hi, lo, hi], 1)]
                    {
                        steps.push(Step {
                            kernel: Kernel::SpanRange,
                            words: vec![cells, lo, hi, to_lo, to_hi, across, down, axis, reach],
                        });
                    }
                    guided(steps, window, shown, gain, scratch, r, plan.eps_luma);
                }
                for c in 0..3 {
                    guided(
                        steps,
                        window,
                        shown,
                        rest + c * n,
                        scratch,
                        r,
                        plan.eps_chroma,
                    );
                }
                self.push(
                    Kernel::SmoothApply,
                    vec![
                        n,
                        input,
                        gain,
                        rest,
                        u32::from(hold),
                        lo,
                        hi,
                        window.width,
                        window.x,
                        window.y,
                        s,
                        cx0,
                        cy0,
                        across,
                        u32::from(plan.held),
                        DEHAZE_KNEE.to_bits(),
                        counters,
                    ],
                );
            }
        }
        Ok(())
    }
}
