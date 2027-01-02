//! Clip effects: pure audio and across-frame image helpers for a host that
//! already demuxed and decoded its media.
//!
//! PIXL demuxes and decodes no media here. Audio arrives as decoded,
//! interleaved `f32` PCM in an [`AudioBuffer`] (the host's decoder is the
//! authority on what the samples are); pictures arrive as `f32` sample
//! slices the host decoded, in the channel order each function states.
//! Every function below is a pure function of its buffers and its stated
//! parameters: no clocks, no devices, no thread pools, no hidden state
//! between calls. A combination a function will not perform is refused by
//! the field to change ([`PixlError::InvalidRequest`]); a non-finite sample
//! the engine itself would hand on is an [`PixlError::Invariant`] naming the
//! stage, the same house rule the document compositor follows.
//!
//! Finite checking is stated per function, not scanned reflexively: the
//! shape-and-finite validation of an input buffer happens once at entry
//! (it is the same order of work as processing the buffer), and the output
//! of the mixing and keying paths is checked once before it is handed on.
//! The reporting and pure sample-wise functions ([`temporal_denoise`],
//! [`smooth_mask`], [`block_flow`], [`track_template`]) state how they
//! treat a non-finite input instead of refusing it, because their
//! signatures return a value, not a result. [`waveform_peaks`] returns a
//! result only so a cancelled call stops; it still states its non-finite
//! rule below.
//!
//! These are plain functions over slices and small parameter records — the
//! `white_balance_from_pixel` / `lens_frame` shape of the surface — not
//! request structs, so they carry no serde derives and no schema roots.
//!
//! ## Stated models (the approximations, up front)
//!
//! - **Mixing** ([`mix`]): each buffer is resampled to the output rate by
//!   linear interpolation at fractional source positions
//!   (`pos = (phase.frame + out_frame) · src_rate / out_rate`, clamped to
//!   the last frame; `phase` is the caller's [`MixPhase`], zero for a
//!   block that starts at its own first frame), channel-mapped by
//!   `out_ch[i] = src[min(i, src_ch − 1)]` (a missing channel repeats the
//!   last one; extra channels are dropped), scaled by its gain and
//!   summed. Buffers are summed in order, one parallel pass per buffer,
//!   so the addition order — and therefore every sample — is identical
//!   at any thread count. The output length is the longest resampled
//!   buffer. There is **no clamp**: a sum past 1.0 is the caller's meter
//!   problem, exactly as stated; only overflow to a non-finite sample is
//!   refused.
//! - **Fades** ([`fades_in_place`]): the head fade spans the first
//!   `fade_in_frames` frames with gain `curve(i / fade_in_frames)`; the
//!   tail fade spans the last `fade_out_frames` frames with gain
//!   `curve((frames − 1 − i) / fade_out_frames)`, so the first and last
//!   frames are 0. Curves: `Linear(t) = t`, `EqualPower(t) = sin(t·π/2)`,
//!   `Smoothstep(t) = t²(3 − 2t)`. The two fades may not overlap.
//! - **Ducking** ([`duck_with_state`]): a deliberately
//!   simplified gain computer. The sidechain is downmixed to mono by
//!   channel mean; per output frame a 10 ms window centred on that
//!   frame's time gives an RMS level in dBFS (floored at −120 dB). The
//!   static target gain is `10^(−(env_db − threshold)₊ / ratio / 20)` —
//!   so `ratio = 1` removes the whole excess over threshold and a larger
//!   ratio removes less — smoothed by a one-pole follower whose
//!   coefficient comes from the attack time constant when the target is
//!   below the current gain and from the release constant otherwise
//!   (`1 − exp(−1/(τ·rate))`, 1 when `τ = 0`). No lookahead, no knee.
//!   [`duck_with_state`] carries only the follower gain between calls:
//!   the ±5 ms RMS window is still computed from call-local frame times,
//!   so it truncates at each call's edges exactly as a fresh call does.
//! - **EQ** ([`biquad`]): RBJ Audio-EQ-Cookbook coefficients designed in
//!   `f64`, cast to `f32`, then run as Direct Form I in `f32` with
//!   per-channel state ([`biquad_with_state`] carries that state between
//!   calls; [`biquad`] starts it at zero per call). Shelves take the RBJ
//!   slope parameter `s > 0`
//!   (`α = sin(ω₀)/2 · √((A + 1/A)·(1/s − 1) + 2)`, `A = 10^(gain_db/40)`):
//!   `s = 1` is the steepest shelf with no overshoot. An `s` so far past 1
//!   that the square root has nothing above 0 under it at this gain is
//!   refused.
//! - **Waveform** ([`waveform_peaks`]): frames are downmixed by channel
//!   mean and partitioned into equal frame ranges; empty buckets read
//!   `(0, 0)`; non-finite downmixed samples are skipped (a bucket of only
//!   non-finite samples also reads `(0, 0)`).
//! - **Chroma key** ([`chroma_key`]): Euclidean distance in RGB from the
//!   key colour; alpha is the smoothstep of distance between `tolerance`
//!   and `tolerance + softness`. Despill pulls the key colour's dominant
//!   channel down toward the larger of the other two by
//!   `other_max + (dom − other_max) · alpha`, i.e. fully at alpha 0 (on
//!   the key) and not at all at alpha 1 (foreground). No spill-strength
//!   parameter exists on this signature by design.
//! - **Temporal denoise** ([`temporal_denoise`]): per sample,
//!   `out = curr + (prev − curr) · strength · exp(−(curr − prev)²/σ²)`, so
//!   a large change (motion, an edge) is trusted and a small one (flat
//!   noise) is pulled toward the previous frame. Pure and per-sample: it
//!   knows no pixel grouping, so pass whole-pixel slices if a caller wants
//!   whole-pixel weights — that caller-side choice is the caller's.
//! - **Stabilisation paths** ([`smooth_path`], [`correction_path`]): a
//!   moving average whose radius is `window / 2` (span `2·radius + 1`),
//!   truncated at the path ends. The correction is `smoothed − original`:
//!   applying `correction[i]` to frame `i` counters the measured offset.
//!   Measuring the offsets (alignment) is a sibling module's job.
//! - **Block flow** ([`block_flow`]): block centres every `block` pixels
//!   starting at `block / 2`; a candidate shift scores the mean absolute
//!   luma difference (luma = mean of the 3 channels) between the block in
//!   `a` and the block offset by that shift in `b`, over the clipped
//!   intersection. Cost is
//!   `O(blocks · (2·search + 1)² · block²)`. Ties break by smaller
//!   Manhattan shift, then lexicographically by `(dx, dy)`. The returned
//!   shift is the motion `a → b`.
//! - **Template tracking** ([`track_template`]): normalised
//!   cross-correlation (Pearson) over candidate centres in the stated
//!   window; a zero-variance template or patch scores 0. Ties break by
//!   closeness to the search centre, then lexicographically.
//! - **Mask smoothing** ([`smooth_mask`]): a One-Euro-lite follower,
//!   `α = clamp(alpha_cut + alpha_pass·|curr − prev|, 0, 1)`,
//!   `out = prev + α·(curr − prev)`, per sample. Steady input converges
//!   to the input; a step moves at least `alpha_cut` of the way at once.

use crate::cancel::Cancel;
use crate::error::PixlError;
use crate::par;

/// Decoded, interleaved `f32` PCM handed to PIXL by the host.
///
/// `samples` holds `frame_count() · channels` values, frame-major. PIXL
/// demuxes and decodes no media: producing these samples is the host
/// decoder's job, and every clipfx function is a pure function of them.
#[derive(Debug, Clone, PartialEq)]
pub struct AudioBuffer {
    pub samples: Vec<f32>,
    pub channels: u16,
    pub sample_rate: u32,
}

impl AudioBuffer {
    /// Interleaved frames: `samples.len() / channels`.
    pub fn frame_count(&self) -> usize {
        if self.channels == 0 {
            0
        } else {
            self.samples.len() / self.channels as usize
        }
    }
}

/// Structural checks plus one finite scan, naming `samples_field` (for
/// example `buffers[2].samples`) in a refusal.
fn validate_audio(buf: &AudioBuffer, samples_field: &str) -> Result<(), PixlError> {
    if buf.channels == 0 {
        return Err(PixlError::invalid("channels", "must be at least 1"));
    }
    if buf.sample_rate == 0 {
        return Err(PixlError::invalid(
            "sample_rate",
            "must be at least 1 (a buffer has no duration at rate 0)",
        ));
    }
    let ch = buf.channels as usize;
    if !buf.samples.len().is_multiple_of(ch) {
        return Err(PixlError::invalid(
            samples_field,
            format!(
                "{} samples is not a whole number of {}-channel frames",
                buf.samples.len(),
                buf.channels
            ),
        ));
    }
    check_finite(&buf.samples, samples_field)
}

fn check_finite(samples: &[f32], field: &str) -> Result<(), PixlError> {
    for (i, v) in samples.iter().enumerate() {
        if !v.is_finite() {
            return Err(PixlError::invalid(
                field,
                format!("sample {i} is {v}; every written sample must be a number"),
            ));
        }
    }
    Ok(())
}

/// The document compositor's post-condition, as a helper: a sample the
/// engine made that is not a number is its own failure, by stage.
pub(crate) fn check_output_finite(samples: &[f32], stage: &str) -> Result<(), PixlError> {
    for (i, v) in samples.iter().enumerate() {
        if !v.is_finite() {
            return Err(PixlError::invariant(
                stage,
                format!("sample {i} is {v} after {stage}"),
            ));
        }
    }
    Ok(())
}

/// The fractional output-frame position a [`mix`] call starts at: the
/// absolute output frame index of its first frame, carried by the caller
/// between chunks of one logical mix. A fresh (zero) phase reproduces
/// call-local indexing from frame 0. [`mix`] advances it by the number
/// of output frames it made, and only on success — a refused or
/// cancelled call leaves it unchanged — so a chunked caller passes the
/// same phase with each continuation buffer and gets the samples a
/// single whole call would have made, bit for bit. A continuation
/// buffer starts at source frame `floor(phase.frame · src_rate /
/// out_rate)` of its logical buffer (per buffer, at its own rate); the
/// fractional remainder is the first frame's interpolation offset, so
/// a boundary at a fractional source position samples the frame the
/// buffer starts with as its left neighbour.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct MixPhase {
    pub frame: f64,
}

/// Mix buffers to one stated output geometry: resample each to
/// `out_rate` by linear interpolation at `(phase.frame + out_frame) ·
/// src_rate / out_rate`, channel-map by `out_ch[i] = src[min(i, src_ch −
/// 1)]`, scale by `gains[i]` and sum. The output length is the longest
/// resampled buffer (`round(frame_count · out_rate / src_rate)` frames
/// per buffer, at least one for a non-empty buffer). No clamp is applied
/// — a sum past 1.0 is the caller's meter problem — but overflow to a
/// non-finite sample is [`PixlError::Invariant`]. Each buffer is added
/// in one parallel pass and buffers are summed in order, so the
/// per-sample addition order is the caller's buffer order at any thread
/// count.
pub fn mix(
    buffers: &[AudioBuffer],
    gains: &[f32],
    out_channels: u16,
    out_rate: u32,
    phase: &mut MixPhase,
    threads: usize,
    cancel: Cancel<'_>,
) -> Result<AudioBuffer, PixlError> {
    if buffers.is_empty() {
        return Err(PixlError::invalid(
            "buffers",
            "must hold at least one buffer to mix",
        ));
    }
    if gains.len() != buffers.len() {
        return Err(PixlError::invalid(
            "gains",
            format!(
                "{} gains for {} buffers — state one gain per buffer",
                gains.len(),
                buffers.len()
            ),
        ));
    }
    if out_channels == 0 {
        return Err(PixlError::invalid("out_channels", "must be at least 1"));
    }
    if out_rate == 0 {
        return Err(PixlError::invalid("out_rate", "must be at least 1"));
    }
    check_finite(gains, "gains")?;
    for (i, b) in buffers.iter().enumerate() {
        validate_audio(b, &format!("buffers[{i}].samples"))?;
    }
    cancel.check("clipfx.mix")?;

    let out_ch = out_channels as usize;
    let mut out_frames = 0usize;
    for b in buffers {
        let src_frames = b.frame_count();
        let frames = if src_frames == 0 {
            0
        } else {
            ((src_frames as f64 * out_rate as f64 / b.sample_rate as f64).round() as usize).max(1)
        };
        out_frames = out_frames.max(frames);
    }

    let mut samples = vec![0.0f32; out_frames * out_ch];
    let phase_frame = phase.frame;
    for (buf, &gain) in buffers.iter().zip(gains.iter()) {
        if gain == 0.0 || buf.frame_count() == 0 {
            continue;
        }
        let src_ch = buf.channels as usize;
        let last = buf.frame_count() - 1;
        // This buffer's chunk-local frame 0 is logical source frame
        // `base` (see `MixPhase`); sample positions are relative to it.
        let base = (phase_frame * buf.sample_rate as f64 / out_rate as f64).floor();
        // One pass per buffer, in buffer order: each output sample's
        // additions therefore happen in the same order as the serial
        // loop, whatever the thread count.
        let parts = par::map_runs(&mut samples, out_ch, threads, |first, run| {
            cancel.check("clipfx.mix")?;
            for (i, frame) in run.chunks_exact_mut(out_ch).enumerate() {
                let f = first + i;
                let pos =
                    (phase_frame + f as f64) * buf.sample_rate as f64 / out_rate as f64 - base;
                if pos >= last as f64 {
                    // Clamped to the last frame (also the extrapolation
                    // end of a round-up in frame count).
                    for (oc, out) in frame.iter_mut().enumerate() {
                        let sc = oc.min(src_ch - 1);
                        *out += gain * buf.samples[last * src_ch + sc];
                    }
                    continue;
                }
                let i0 = pos.floor() as usize;
                let frac = (pos - i0 as f64) as f32;
                for (oc, out) in frame.iter_mut().enumerate() {
                    let sc = oc.min(src_ch - 1);
                    let a = buf.samples[i0 * src_ch + sc];
                    let b = buf.samples[(i0 + 1) * src_ch + sc];
                    *out += gain * (a + (b - a) * frac);
                }
            }
            Ok::<(), PixlError>(())
        });
        for part in parts {
            part?;
        }
    }
    check_output_finite(&samples, "clipfx.mix")?;
    phase.frame += out_frames as f64;
    Ok(AudioBuffer {
        samples,
        channels: out_channels,
        sample_rate: out_rate,
    })
}

/// The ducking follower's carried state: its current gain, `1.0` for a
/// fresh follower. [`duck_with_state`] reads it as the gain before the
/// first frame and writes back the gain after the last, on success only
/// — a refused or cancelled call leaves it unchanged. It carries the
/// follower only: the ±5 ms RMS window is addressed by call-local frame
/// times, so a chunked caller's later chunks measure the sidechain from
/// its start again and the window truncates at each call's edges.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DuckState {
    pub gain: f64,
}

impl Default for DuckState {
    fn default() -> Self {
        DuckState { gain: 1.0 }
    }
}

/// Duck `mix_in` under `sidechain` by the simplified gain computer stated
/// in the module docs: a 10 ms centred RMS window over the sidechain's
/// mono downmix per output frame, a static target
/// `10^(−(env_db − threshold_db)₊ / ratio / 20)`, and one-pole smoothing
/// with the attack constant while the gain falls and the release
/// constant while it rises. The sidechain may have any channel count or
/// rate (its frames are addressed by time); past its end it reads as
/// silence, so the gain releases to 1. Returns a new buffer at the mix's
/// own geometry. The per-frame targets and the final gain application
/// run in parallel; the follower recurrence between them is serial, in
/// frame order, so its gains — and every sample — are identical at any
/// thread count. `state` carries the follower gain across calls (see
/// [`DuckState`]).
#[expect(clippy::too_many_arguments)]
pub fn duck_with_state(
    mix_in: &AudioBuffer,
    sidechain: &AudioBuffer,
    threshold_db: f32,
    ratio: f32,
    attack_secs: f64,
    release_secs: f64,
    state: &mut DuckState,
    threads: usize,
    cancel: Cancel<'_>,
) -> Result<AudioBuffer, PixlError> {
    validate_audio(mix_in, "mix.samples")?;
    validate_audio(sidechain, "sidechain.samples")?;
    if !threshold_db.is_finite() {
        return Err(PixlError::invalid(
            "threshold_db",
            format!("must be finite, got {threshold_db}"),
        ));
    }
    if !ratio.is_finite() || ratio < 1.0 {
        return Err(PixlError::invalid(
            "ratio",
            format!("must be finite and at least 1, got {ratio}"),
        ));
    }
    for (field, secs) in [("attack_secs", attack_secs), ("release_secs", release_secs)] {
        if !secs.is_finite() || secs < 0.0 {
            return Err(PixlError::invalid(
                field,
                format!("must be a finite, non-negative time constant in seconds, got {secs}"),
            ));
        }
    }
    cancel.check("clipfx.duck")?;

    // Prefix sums of squared mono sidechain samples, so each mix frame's
    // 10 ms window is O(1).
    let sc_ch = sidechain.channels as usize;
    let sc_frames = sidechain.frame_count();
    let mut prefix = vec![0.0f64; sc_frames + 1];
    for i in 1..=sc_frames {
        let frame = &sidechain.samples[(i - 1) * sc_ch..i * sc_ch];
        let mono = frame.iter().sum::<f32>() / sc_ch as f32;
        prefix[i] = prefix[i - 1] + mono as f64 * mono as f64;
    }

    let coeff = |tau_secs: f64, rate: u32| -> f64 {
        if tau_secs <= 0.0 {
            1.0
        } else {
            1.0 - (-1.0 / (tau_secs * rate as f64)).exp()
        }
    };
    let attack = coeff(attack_secs, mix_in.sample_rate);
    let release = coeff(release_secs, mix_in.sample_rate);

    let ch = mix_in.channels as usize;
    let frames = mix_in.frame_count();
    // Phase 1 (parallel): each frame's static target gain. The window
    // arithmetic is the serial loop's, frame for frame.
    let target_parts = par::map_ranges(frames, threads, |first, count| {
        cancel.check("clipfx.duck")?;
        let mut targets = Vec::with_capacity(count);
        for f in first..first + count {
            let t = f as f64 / mix_in.sample_rate as f64;
            let rate = sidechain.sample_rate as f64;
            let lo = ((t - 0.005) * rate).round().clamp(0.0, sc_frames as f64) as usize;
            let hi = ((t + 0.005) * rate).round().clamp(0.0, sc_frames as f64) as usize;
            targets.push(if hi > lo && sc_frames > 0 {
                let ms = (prefix[hi] - prefix[lo]).max(0.0) / (hi - lo) as f64;
                let env_db = if ms <= 1e-12 {
                    -120.0
                } else {
                    10.0 * ms.log10()
                };
                let excess = (env_db - threshold_db as f64).max(0.0);
                10f64.powf(-excess / ratio as f64 / 20.0)
            } else {
                1.0
            });
        }
        Ok::<_, PixlError>(targets)
    });
    let mut targets = Vec::with_capacity(frames);
    for part in target_parts {
        targets.extend(part?);
    }
    cancel.check("clipfx.duck")?;

    // Phase 2 (serial): the one-pole follower recurrence, in frame
    // order, starting from the carried gain.
    let mut gain = state.gain;
    let mut gains = Vec::with_capacity(frames);
    for &target in &targets {
        let c = if target < gain { attack } else { release };
        gain += c * (target - gain);
        gains.push(gain);
    }

    // Phase 3 (parallel): apply each frame's gain to its own samples.
    let mut samples = mix_in.samples.clone();
    let parts = par::map_runs(&mut samples, ch, threads, |first, run| {
        cancel.check("clipfx.duck")?;
        for (i, frame) in run.chunks_exact_mut(ch).enumerate() {
            let g = gains[first + i];
            if g != 1.0 {
                let g = g as f32;
                for s in frame.iter_mut() {
                    *s *= g;
                }
            }
        }
        Ok::<(), PixlError>(())
    });
    for part in parts {
        part?;
    }
    check_output_finite(&samples, "clipfx.duck")?;
    state.gain = gain;
    Ok(AudioBuffer {
        samples,
        channels: mix_in.channels,
        sample_rate: mix_in.sample_rate,
    })
}

/// One RBJ biquad's shape and stated parameters. `fc_hz` must lie in
/// `(0, sample_rate / 2)`; `q` and the shelf slope `s` must be positive, and
/// `s` small enough for `gain_db` that the shelf exists.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum BiquadKind {
    LowPass { fc_hz: f32, q: f32 },
    HighPass { fc_hz: f32, q: f32 },
    Peaking { fc_hz: f32, gain_db: f32, q: f32 },
    LowShelf { fc_hz: f32, gain_db: f32, s: f32 },
    HighShelf { fc_hz: f32, gain_db: f32, s: f32 },
}

/// The parameters of one [`biquad`] section.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BiquadParams {
    pub kind: BiquadKind,
}

/// Normalised coefficients (Direct Form I, `a0 == 1`), designed in `f64`
/// and carried into the `f32` process as `f32`.
struct Coeffs {
    b0: f32,
    b1: f32,
    b2: f32,
    a1: f32,
    a2: f32,
}

fn design_biquad(kind: BiquadKind, sample_rate: u32) -> Result<Coeffs, PixlError> {
    let (fc_hz, gain_db, alpha) = match kind {
        BiquadKind::LowPass { fc_hz, q } | BiquadKind::HighPass { fc_hz, q } => {
            check_fc(fc_hz, sample_rate)?;
            check_positive(q, "kind.q")?;
            let w0 = 2.0 * std::f64::consts::PI * fc_hz as f64 / sample_rate as f64;
            (fc_hz, 0.0f32, w0.sin() / (2.0 * q as f64))
        }
        BiquadKind::Peaking { fc_hz, gain_db, q } => {
            check_fc(fc_hz, sample_rate)?;
            check_positive(q, "kind.q")?;
            check_finite_value(gain_db, "kind.gain_db")?;
            let w0 = 2.0 * std::f64::consts::PI * fc_hz as f64 / sample_rate as f64;
            (fc_hz, gain_db, w0.sin() / (2.0 * q as f64))
        }
        BiquadKind::LowShelf { fc_hz, gain_db, s }
        | BiquadKind::HighShelf { fc_hz, gain_db, s } => {
            check_fc(fc_hz, sample_rate)?;
            check_finite_value(gain_db, "kind.gain_db")?;
            let w0 = 2.0 * std::f64::consts::PI * fc_hz as f64 / sample_rate as f64;
            let alpha = w0.sin() / 2.0 * shelf_damping(gain_db, s, "kind.s")?;
            (fc_hz, gain_db, alpha)
        }
    };
    let w0 = 2.0 * std::f64::consts::PI * fc_hz as f64 / sample_rate as f64;
    let (sn, cs) = (w0.sin(), w0.cos());
    let _ = sn;
    let a_gain = 10f64.powf(gain_db as f64 / 40.0);
    let (b0, b1, b2, a0, a1, a2) = match kind {
        BiquadKind::LowPass { .. } => (
            (1.0 - cs) / 2.0,
            1.0 - cs,
            (1.0 - cs) / 2.0,
            1.0 + alpha,
            -2.0 * cs,
            1.0 - alpha,
        ),
        BiquadKind::HighPass { .. } => (
            (1.0 + cs) / 2.0,
            -(1.0 + cs),
            (1.0 + cs) / 2.0,
            1.0 + alpha,
            -2.0 * cs,
            1.0 - alpha,
        ),
        BiquadKind::Peaking { .. } => (
            1.0 + alpha * a_gain,
            -2.0 * cs,
            1.0 - alpha * a_gain,
            1.0 + alpha / a_gain,
            -2.0 * cs,
            1.0 - alpha / a_gain,
        ),
        BiquadKind::LowShelf { .. } => {
            let k = 2.0 * a_gain.sqrt() * alpha;
            (
                a_gain * ((a_gain + 1.0) - (a_gain - 1.0) * cs + k),
                2.0 * a_gain * ((a_gain - 1.0) - (a_gain + 1.0) * cs),
                a_gain * ((a_gain + 1.0) - (a_gain - 1.0) * cs - k),
                (a_gain + 1.0) + (a_gain - 1.0) * cs + k,
                -2.0 * ((a_gain - 1.0) + (a_gain + 1.0) * cs),
                (a_gain + 1.0) + (a_gain - 1.0) * cs - k,
            )
        }
        BiquadKind::HighShelf { .. } => {
            let k = 2.0 * a_gain.sqrt() * alpha;
            (
                a_gain * ((a_gain + 1.0) + (a_gain - 1.0) * cs + k),
                -2.0 * a_gain * ((a_gain - 1.0) + (a_gain + 1.0) * cs),
                a_gain * ((a_gain + 1.0) + (a_gain - 1.0) * cs - k),
                (a_gain + 1.0) - (a_gain - 1.0) * cs + k,
                2.0 * ((a_gain - 1.0) - (a_gain + 1.0) * cs),
                (a_gain + 1.0) - (a_gain - 1.0) * cs - k,
            )
        }
    };
    Ok(Coeffs {
        b0: (b0 / a0) as f32,
        b1: (b1 / a0) as f32,
        b2: (b2 / a0) as f32,
        a1: (a1 / a0) as f32,
        a2: (a2 / a0) as f32,
    })
}

/// The cookbook's `1/Q` of a shelf of slope `s`:
/// `√((A + 1/A)·(1/s − 1) + 2)`. Refused by `field`.
pub(crate) fn shelf_damping(gain_db: f32, s: f32, field: &str) -> Result<f64, PixlError> {
    let a = 10f64.powf(f64::from(gain_db) / 40.0);
    let under = (a + 1.0 / a) * (1.0 / f64::from(s) - 1.0) + 2.0;
    if !(s.is_finite() && s > 0.0 && under.is_finite() && under > 0.0) {
        return Err(PixlError::invalid(
            field,
            format!(
                "the RBJ shelf slope must be above 0 and give a shelf at {gain_db} dB, got {s}"
            ),
        ));
    }
    Ok(under.sqrt())
}

fn check_fc(fc_hz: f32, sample_rate: u32) -> Result<(), PixlError> {
    let nyquist = sample_rate as f32 / 2.0;
    if !fc_hz.is_finite() || fc_hz <= 0.0 || fc_hz >= nyquist {
        return Err(PixlError::invalid(
            "kind.fc_hz",
            format!("must lie in (0, {nyquist}) at a {sample_rate} Hz rate, got {fc_hz}"),
        ));
    }
    Ok(())
}

fn check_positive(v: f32, field: &str) -> Result<(), PixlError> {
    if !v.is_finite() || v <= 0.0 {
        return Err(PixlError::invalid(
            field,
            format!("must be finite and positive, got {v}"),
        ));
    }
    Ok(())
}

fn check_finite_value(v: f32, field: &str) -> Result<(), PixlError> {
    if !v.is_finite() {
        return Err(PixlError::invalid(
            field,
            format!("must be finite, got {v}"),
        ));
    }
    Ok(())
}

/// One biquad section's per-channel Direct Form I state: the previous
/// two inputs and outputs of each channel. An all-empty state (the
/// [`Default`]) is zero state, sized to the buffer's channel count on
/// its first non-empty block; a sized state must hold exactly one entry
/// per channel or it is refused by field `state`. Carrying one state
/// across calls makes chunked processing bit-identical to one whole
/// call: the recurrence never resets at a chunk edge. An empty block
/// leaves the state exactly as it was. State is the caller's to keep or
/// drop — the engine keeps none between renders (cross-render
/// persistence is a later graph concern, S12).
#[derive(Debug, Clone, PartialEq, Default)]
pub struct BiquadState {
    pub x1: Vec<f32>,
    pub x2: Vec<f32>,
    pub y1: Vec<f32>,
    pub y2: Vec<f32>,
}

/// Run one RBJ biquad section in place, per channel, Direct Form I,
/// carrying `state` across the block: the previous two inputs and
/// outputs of each channel seed the first samples and are updated to
/// the last ones. Coefficients are designed in `f64` and cast to `f32`
/// for the process. The recurrence is serial in frame order — it has
/// no parallel form — but the block is processed in chunks of 4096
/// frames with a cancel check per chunk, the state's reason to exist
/// here. The result is checked finite before it is written back; on
/// any refusal (cancel included) both the buffer and the state are
/// left exactly as they were handed in.
pub fn biquad_with_state(
    buf: &mut AudioBuffer,
    params: BiquadParams,
    state: &mut BiquadState,
    cancel: Cancel<'_>,
) -> Result<(), PixlError> {
    validate_audio(buf, "samples")?;
    let c = design_biquad(params.kind, buf.sample_rate)?;
    cancel.check("clipfx.biquad")?;
    let ch = buf.channels as usize;
    let frames = buf.frame_count();
    if frames == 0 {
        return Ok(());
    }
    let saved = state.clone();
    let ran = (|| -> Result<Vec<f32>, PixlError> {
        if state.x1.is_empty() && state.x2.is_empty() && state.y1.is_empty() && state.y2.is_empty()
        {
            state.x1 = vec![0.0f32; ch];
            state.x2 = vec![0.0f32; ch];
            state.y1 = vec![0.0f32; ch];
            state.y2 = vec![0.0f32; ch];
        } else if [
            state.x1.len(),
            state.x2.len(),
            state.y1.len(),
            state.y2.len(),
        ]
        .iter()
        .any(|&n| n != ch)
        {
            return Err(PixlError::invalid(
                "state",
                format!(
                    "the biquad state must hold one entry per channel ({ch}) or be empty (zero state)"
                ),
            ));
        }
        let mut out = buf.samples.clone();
        let mut first = 0usize;
        while first < frames {
            cancel.check("clipfx.biquad")?;
            let end = (first + 4096).min(frames);
            for f in first..end {
                for ci in 0..ch {
                    let idx = f * ch + ci;
                    let x = buf.samples[idx];
                    let y = c.b0 * x + c.b1 * state.x1[ci] + c.b2 * state.x2[ci]
                        - c.a1 * state.y1[ci]
                        - c.a2 * state.y2[ci];
                    state.x2[ci] = state.x1[ci];
                    state.x1[ci] = x;
                    state.y2[ci] = state.y1[ci];
                    state.y1[ci] = y;
                    out[idx] = y;
                }
            }
            first = end;
        }
        check_output_finite(&out, "clipfx.biquad")?;
        Ok(out)
    })();
    match ran {
        Ok(out) => {
            buf.samples = out;
            Ok(())
        }
        Err(e) => {
            *state = saved;
            Err(e)
        }
    }
}

/// [`biquad_with_state`] with zero initial state: each channel's state
/// starts at zero, so the first samples carry the filter's step
/// response, and nothing survives the call. Cross-render state
/// persistence is S12's; until then a graph node calling this wrapper
/// restarts the filter at every block.
pub fn biquad(buf: &mut AudioBuffer, params: BiquadParams) -> Result<(), PixlError> {
    biquad_with_state(buf, params, &mut BiquadState::default(), Cancel::NONE)
}

/// Min/max per bucket over the mono downmix (channel mean) of `buf`.
/// Frames are partitioned into `buckets` contiguous ranges
/// `[i·n/buckets, (i+1)·n/buckets)`; a bucket with no finite sample
/// reads `(0, 0)`. Buckets are computed in parallel — each bucket's
/// min/max is independent of the others, so the result is identical at
/// any thread count — and a cancelled call returns
/// [`PixlError::Cancelled`] instead of a partial waveform. `buckets ==
/// 0` returns an empty vector.
pub fn waveform_peaks(
    buf: &AudioBuffer,
    buckets: usize,
    threads: usize,
    cancel: Cancel<'_>,
) -> Result<Vec<(f32, f32)>, PixlError> {
    if buckets == 0 || buf.channels == 0 {
        return Ok(Vec::new());
    }
    cancel.check("clipfx.waveform_peaks")?;
    let ch = buf.channels as usize;
    let frames = buf.samples.len() / ch;
    let mono =
        |f: usize| -> f32 { buf.samples[f * ch..(f + 1) * ch].iter().sum::<f32>() / ch as f32 };
    let parts = par::map_ranges(buckets, threads, |first, count| {
        cancel.check("clipfx.waveform_peaks")?;
        let mut peaks = Vec::with_capacity(count);
        for b in first..first + count {
            let lo = b * frames / buckets;
            let hi = ((b + 1) * frames / buckets).max(lo);
            let (mut mn, mut mx, mut seen) = (0.0f32, 0.0f32, false);
            for f in lo..hi {
                let v = mono(f);
                if !v.is_finite() {
                    continue;
                }
                if !seen {
                    mn = v;
                    mx = v;
                    seen = true;
                } else {
                    mn = mn.min(v);
                    mx = mx.max(v);
                }
            }
            peaks.push(if seen { (mn, mx) } else { (0.0, 0.0) });
        }
        Ok::<_, PixlError>(peaks)
    });
    let mut peaks = Vec::with_capacity(buckets);
    for part in parts {
        peaks.extend(part?);
    }
    Ok(peaks)
}

/// Refuse a [`chroma_key`] that cannot run, by its field.
pub(crate) fn check_key(key: [f32; 3], tolerance: f32, softness: f32) -> Result<(), PixlError> {
    check_finite(&key, "key")?;
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(PixlError::invalid(
            "tolerance",
            format!("must be finite and non-negative, got {tolerance}"),
        ));
    }
    if !softness.is_finite() || softness <= 0.0 {
        return Err(PixlError::invalid(
            "softness",
            format!("must be finite and positive, got {softness}"),
        ));
    }
    Ok(())
}

/// Chroma-key an RGBA `f32` picture (stride 4; the input alpha is
/// ignored) against `key` in RGB. Returns `(alpha, despilled_rgb)`:
/// alpha per pixel is the smoothstep of the RGB distance from the key
/// between `tolerance` and `tolerance + softness` (0 on the key, 1 far
/// from it), and `despilled_rgb` is the input RGB with the key's dominant
/// channel pulled toward the larger of the other two by the stated
/// `other_max + (dom − other_max) · alpha` rule. `softness` must be
/// positive (a zero softness is a hard edge this function states it will
/// not guess at); `tolerance` must be non-negative. Inputs and outputs
/// are finite-checked; the output check is an invariant, the input check
/// names the `rgba` field.
#[expect(clippy::too_many_arguments)]
pub fn chroma_key(
    rgba: &[f32],
    w: u32,
    h: u32,
    key: [f32; 3],
    tolerance: f32,
    softness: f32,
    threads: usize,
    cancel: Cancel<'_>,
) -> Result<(Vec<f32>, Vec<f32>), PixlError> {
    if w == 0 {
        return Err(PixlError::invalid("width", "must be at least 1"));
    }
    if h == 0 {
        return Err(PixlError::invalid("height", "must be at least 1"));
    }
    let expected = w as usize * h as usize * 4;
    if rgba.len() != expected {
        return Err(PixlError::invalid(
            "rgba",
            format!(
                "{} x {} RGBA needs {expected} samples, got {}",
                w,
                h,
                rgba.len()
            ),
        ));
    }
    check_finite(rgba, "rgba")?;
    check_key(key, tolerance, softness)?;

    let dom = if key[0] >= key[1] && key[0] >= key[2] {
        0
    } else if key[1] >= key[2] {
        1
    } else {
        2
    };
    let wu = w as usize;
    let n = wu * h as usize;
    let parts = par::map_ranges_min(
        h as usize,
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first_row, rows| {
            cancel.check("clipfx.chroma_key")?;
            let mut a_out = Vec::with_capacity(rows * wu);
            let mut rgb_out = Vec::with_capacity(rows * wu * 3);
            for px in first_row * wu..(first_row + rows) * wu {
                let c = &rgba[px * 4..px * 4 + 3];
                let d0 = c[0] - key[0];
                let d1 = c[1] - key[1];
                let d2 = c[2] - key[2];
                let dist = (d0 * d0 + d1 * d1 + d2 * d2).sqrt();
                let t = ((dist - tolerance) / softness).clamp(0.0, 1.0);
                let a = t * t * (3.0 - 2.0 * t);
                a_out.push(a);
                let other_max = (0..3)
                    .filter(|&i| i != dom)
                    .map(|i| c[i])
                    .fold(f32::MIN, f32::max);
                let mut out = [c[0], c[1], c[2]];
                if out[dom] > other_max {
                    out[dom] = other_max + (out[dom] - other_max) * a;
                }
                rgb_out.extend_from_slice(&out);
            }
            Ok::<_, PixlError>((a_out, rgb_out))
        },
    );
    let mut alpha = Vec::with_capacity(n);
    let mut rgb = Vec::with_capacity(n * 3);
    for part in parts {
        let (a, r) = part?;
        alpha.extend_from_slice(&a);
        rgb.extend_from_slice(&r);
    }
    check_output_finite(&rgb, "clipfx.chroma_key")?;
    for (i, v) in alpha.iter().enumerate() {
        if !v.is_finite() || !(0.0..=1.0).contains(v) {
            return Err(PixlError::invariant(
                "clipfx.chroma_key",
                format!("alpha sample {i} is {v} after chroma keying"),
            ));
        }
    }
    Ok((alpha, rgb))
}

/// The default σ of [`temporal_denoise`] (per sample, in sample units).
pub const TEMPORAL_DENOISE_DEFAULT_SIGMA: f32 = 0.1;

/// Temporal denoise parameters: how far a small change is pulled toward
/// the previous frame (`strength`, clamped to `0..=1` when applied) and
/// the scale σ of "small" (`sigma`, a value that is not positive with a
/// normal square reads as [`TEMPORAL_DENOISE_DEFAULT_SIGMA`] when applied).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TemporalDenoise {
    pub strength: f32,
    pub sigma: f32,
}

impl TemporalDenoise {
    /// `out = curr + (prev − curr) · strength · exp(−(curr − prev)²/σ²)`
    /// per sample. The output is as long as the shorter input; a
    /// non-finite difference trusts `curr` (weight 0), and identical
    /// frames are returned unchanged (the difference is 0).
    pub fn apply(&self, prev: &[f32], curr: &[f32]) -> Vec<f32> {
        let strength = if self.strength.is_finite() {
            self.strength.clamp(0.0, 1.0)
        } else {
            0.0
        };
        let sigma = if self.sigma > 0.0 && (self.sigma * self.sigma).is_normal() {
            self.sigma
        } else {
            TEMPORAL_DENOISE_DEFAULT_SIGMA
        };
        let var = sigma * sigma;
        prev.iter()
            .zip(curr.iter())
            .map(|(&p, &c)| {
                let diff = c - p;
                let w = if diff.is_finite() {
                    (-(diff * diff) / var).exp()
                } else {
                    0.0
                };
                c + (p - c) * strength * w
            })
            .collect()
    }
}

/// Moving-average smoothing of a per-frame offset path. The radius is
/// `window / 2`, so the span is `2·radius + 1` samples; the span is
/// truncated at the path ends (edge-clamped). `window ≤ 1` is the
/// identity.
pub fn smooth_path(offsets: &[[f32; 2]], window: usize) -> Vec<[f32; 2]> {
    let radius = window / 2;
    if radius == 0 || offsets.is_empty() {
        return offsets.to_vec();
    }
    let n = offsets.len();
    offsets
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let lo = i.saturating_sub(radius);
            let hi = (i + radius).min(n - 1);
            let mut acc = [0.0f64; 2];
            for o in &offsets[lo..=hi] {
                acc[0] += o[0] as f64;
                acc[1] += o[1] as f64;
            }
            let count = (hi - lo + 1) as f64;
            [(acc[0] / count) as f32, (acc[1] / count) as f32]
        })
        .collect()
}

/// The correction to apply per frame: `smoothed − original` (see
/// [`smooth_path`] for the smoothing). Applying `correction[i]` to frame
/// `i` counters the measured offset `offsets[i]`; a constant path has a
/// zero correction.
pub fn correction_path(offsets: &[[f32; 2]], window: usize) -> Vec<[f32; 2]> {
    let smoothed = smooth_path(offsets, window);
    smoothed
        .iter()
        .zip(offsets.iter())
        .map(|(s, o)| [s[0] - o[0], s[1] - o[1]])
        .collect()
}

/// Coarse block-matching motion `a → b` between two 3-channel `f32`
/// pictures of `w × h`. Block centres sit every `block` pixels starting
/// at `block / 2`; each centre's block (`block × block`, clipped to the
/// picture) is matched against the same block offset by every shift in
/// `±search` by mean absolute luma difference (luma = mean of 3
/// channels) over the clipped intersection. Ties break by smaller
/// Manhattan shift, then lexicographically by `(dx, dy)`; the returned
/// shift is the motion from `a` to `b`. Cost is
/// `O(blocks · (2·search + 1)² · block²)`.
///
/// This is a reporting function, so invalid geometry (`block == 0`, a
/// zero side, or a buffer that is not `w·h·3`) returns an empty vector
/// rather than an error; a negative `search` reads as 0.
#[expect(clippy::too_many_arguments)]
pub fn block_flow(
    a: &[f32],
    b: &[f32],
    w: u32,
    h: u32,
    block: u32,
    search: i32,
    threads: usize,
    cancel: Cancel<'_>,
) -> Result<Vec<[i32; 2]>, PixlError> {
    let expected = w as usize * h as usize * 3;
    if a.len() != expected || b.len() != expected {
        return Ok(Vec::new());
    }
    // Each picture's luma once, however many shifts read it.
    let luma = |rgb: &[f32]| {
        let mut out = vec![0f32; rgb.len() / 3];
        par::for_each_run_min(
            &mut out,
            1,
            par::MIN_UNITS_PER_RUN,
            &par::Threads::Scoped(threads as u32),
            |first, run| {
                let pixels = rgb[first * 3..].as_chunks::<3>().0;
                for (v, p) in run.iter_mut().zip(pixels) {
                    *v = (p[0] + p[1] + p[2]) / 3.0;
                }
            },
        );
        out
    };
    luma_flow(&luma(a), &luma(b), w, h, block, search, threads, cancel)
}

/// [`block_flow`] between two luma planes of `w × h`.
#[expect(clippy::too_many_arguments)]
pub(crate) fn luma_flow(
    a: &[f32],
    b: &[f32],
    w: u32,
    h: u32,
    block: u32,
    search: i32,
    threads: usize,
    cancel: Cancel<'_>,
) -> Result<Vec<[i32; 2]>, PixlError> {
    let expected = w as usize * h as usize;
    if block == 0 || w == 0 || h == 0 || a.len() != expected || b.len() != expected {
        return Ok(Vec::new());
    }
    // A shift of a whole side or more meets nothing, so none is looked at.
    let search_x = search.max(0).min(w as i32 - 1);
    let search_y = search.max(0).min(h as i32 - 1);
    let half = (block / 2) as i32;
    let size = block as i32;
    let mut centres_x = Vec::new();
    let mut cx = half;
    while cx < w as i32 {
        centres_x.push(cx);
        cx += size;
    }
    let mut centres_y = Vec::new();
    let mut cy = half;
    while cy < h as i32 {
        centres_y.push(cy);
        cy += size;
    }

    let row_parts = par::map_ranges_min(
        centres_y.len(),
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first_row, rows| {
            cancel.check("clipfx.block_flow")?;
            let mut row_flow = Vec::with_capacity(rows * centres_x.len());
            for &cy in &centres_y[first_row..first_row + rows] {
                for &cx in &centres_x {
                    let mut best: Option<(f32, i32, i32, i32)> = None; // (sad, dx, dy, manhattan)
                    for dy in -search_y..=search_y {
                        cancel.check("clipfx.block_flow")?;
                        for dx in -search_x..=search_x {
                            let mut sum = 0.0f32;
                            let mut count = 0usize;
                            // The block's part of the picture that the shift
                            // keeps in the picture.
                            let (left, top) = (cx - half, cy - half);
                            let x0 = left.max(0).max(-dx);
                            let x1 = left.saturating_add(size).min(w as i32).min(w as i32 - dx);
                            let y0 = top.max(0).max(-dy);
                            let y1 = top.saturating_add(size).min(h as i32).min(h as i32 - dy);
                            if x0 >= x1 {
                                continue;
                            }
                            let long = (x1 - x0) as usize;
                            for y in y0..y1 {
                                let from = y as usize * w as usize + x0 as usize;
                                let to = (y + dy) as usize * w as usize + (x0 + dx) as usize;
                                for (p, q) in a[from..][..long].iter().zip(&b[to..][..long]) {
                                    sum += (p - q).abs();
                                }
                                count += long;
                            }
                            if count == 0 {
                                continue;
                            }
                            let sad = sum / count as f32;
                            let manhattan = dx.abs() + dy.abs();
                            let better = match &best {
                                None => true,
                                Some((bs, bdx, bdy, bm)) => {
                                    sad < *bs
                                        || (sad == *bs && (manhattan, dx, dy) < (*bm, *bdx, *bdy))
                                }
                            };
                            if better {
                                best = Some((sad, dx, dy, manhattan));
                            }
                        }
                    }
                    row_flow.push(match best {
                        Some((_, dx, dy, _)) => [dx, dy],
                        None => [0, 0],
                    });
                }
            }
            Ok::<_, PixlError>(row_flow)
        },
    );
    let mut flow = Vec::with_capacity(centres_x.len() * centres_y.len());
    for part in row_parts {
        flow.extend(part?);
    }
    Ok(flow)
}

/// Best normalised-cross-correlation match of `template` (`tw × th`,
/// grey) in `frame` (`fw × fh`, grey) over candidate centres within
/// `radius` of `search_centre` (a centre is the template's centre,
/// `top-left + (tw/2, th/2)`; the template must lie wholly inside the
/// frame). Returns `(centre_x, centre_y, ncc)`; a zero-variance template
/// or patch scores 0. Ties break by closeness to `search_centre`, then
/// lexicographically. Invalid geometry (a zero side, a buffer of the
/// wrong length, a negative radius) returns `None`.
#[expect(clippy::too_many_arguments)]
pub fn track_template(
    frame: &[f32],
    fw: u32,
    fh: u32,
    template: &[f32],
    tw: u32,
    th: u32,
    search_centre: (i32, i32),
    radius: i32,
    threads: usize,
    cancel: Cancel<'_>,
) -> Result<Option<(i32, i32, f32)>, PixlError> {
    if fw == 0 || fh == 0 || tw == 0 || th == 0 || radius < 0 {
        return Ok(None);
    }
    if frame.len() != fw as usize * fh as usize || template.len() != tw as usize * th as usize {
        return Ok(None);
    }
    let n = template.len() as f64;
    let t_mean = template.iter().map(|&v| v as f64).sum::<f64>() / n;
    let t_var = template
        .iter()
        .map(|&v| (v as f64 - t_mean).powi(2))
        .sum::<f64>()
        / n;

    // Only the centres within `radius` that keep the template inside the
    // frame are walked, so the cost is the frame's however large `radius` is.
    let legal = |centre: i32, side: u32, frame: u32| {
        let (centre, radius) = (i64::from(centre), i64::from(radius));
        let first = i64::from(side / 2);
        let last = i64::from(frame) - i64::from(side) + first;
        ((centre - radius).max(first), (centre + radius).min(last))
    };
    let (cx_lo, cx_hi) = legal(search_centre.0, tw, fw);
    let (cy_lo, cy_hi) = legal(search_centre.1, th, fh);
    let cy_count = (cy_hi - cy_lo + 1).max(0);
    let row_parts = par::map_ranges_min(
        cy_count as usize,
        1,
        &crate::par::Threads::Scoped(threads as u32),
        |first_row, rows| {
            cancel.check("clipfx.track_template")?;
            let mut row_bests: Vec<Option<(f64, i64, i32, i32)>> = Vec::with_capacity(rows);
            for r in first_row..first_row + rows {
                cancel.check("clipfx.track_template")?;
                let mut row_best: Option<(f64, i64, i32, i32)> = None;
                // Legal centres lie inside the frame, so they fit `i32`.
                let cy = (cy_lo + r as i64) as i32;
                for cx in cx_lo..=cx_hi {
                    let cx = cx as i32;
                    let tlx = cx - tw as i32 / 2;
                    let tly = cy - th as i32 / 2;
                    let mut p_mean = 0.0f64;
                    for row in 0..th as i32 {
                        let base = ((tly + row) as u32 * fw + tlx as u32) as usize;
                        for col in 0..tw as usize {
                            p_mean += frame[base + col] as f64;
                        }
                    }
                    p_mean /= n;
                    let (mut cov, mut p_var) = (0.0f64, 0.0f64);
                    for row in 0..th as i32 {
                        let base = ((tly + row) as u32 * fw + tlx as u32) as usize;
                        for col in 0..tw as usize {
                            let p = frame[base + col] as f64 - p_mean;
                            p_var += p * p;
                            cov += p * (template[row as usize * tw as usize + col] as f64 - t_mean);
                        }
                    }
                    p_var /= n;
                    let ncc = if t_var <= 0.0 || p_var <= 0.0 {
                        0.0
                    } else {
                        cov / n / (t_var.sqrt() * p_var.sqrt())
                    };
                    let dx = i64::from(cx) - i64::from(search_centre.0);
                    let dy = i64::from(cy) - i64::from(search_centre.1);
                    let dist2 = dx.saturating_mul(dx).saturating_add(dy.saturating_mul(dy));
                    let better = match &row_best {
                        None => true,
                        Some((bn, bd, bx, by)) => {
                            ncc > *bn + 1e-12
                                || ((ncc - *bn).abs() <= 1e-12 && (dist2, cx, cy) < (*bd, *bx, *by))
                        }
                    };
                    if better {
                        row_best = Some((ncc, dist2, cx, cy));
                    }
                }
                row_bests.push(row_best);
            }
            Ok::<_, PixlError>(row_bests)
        },
    );
    let mut best: Option<(f64, i64, i32, i32)> = None;
    for part in row_parts {
        for (ncc, dist2, cx, cy) in part?.into_iter().flatten() {
            let better = match &best {
                None => true,
                Some((bn, bd, bx, by)) => {
                    ncc > *bn + 1e-12
                        || ((ncc - *bn).abs() <= 1e-12 && (dist2, cx, cy) < (*bd, *bx, *by))
                }
            };
            if better {
                best = Some((ncc, dist2, cx, cy));
            }
        }
    }
    Ok(best.map(|(ncc, _, cx, cy)| (cx, cy, ncc as f32)))
}

/// One-Euro-lite temporal smoothing of a mask plane, per sample:
/// `α = clamp(alpha_cut + alpha_pass · |curr − prev|, 0, 1)`,
/// `out = prev + α·(curr − prev)`. Steady input converges to the input
/// (a step moves at least the cut fraction at once, and faster when the
/// change is large). Both alphas are clamped to `0..=1` when applied (a
/// non-finite alpha reads as 0). The output is as long as the shorter
/// input; a non-finite difference passes `curr` through.
pub fn smooth_mask(prev: &[f32], curr: &[f32], alpha_pass: f32, alpha_cut: f32) -> Vec<f32> {
    let clamp01 = |v: f32| {
        if v.is_finite() {
            v.clamp(0.0, 1.0)
        } else {
            0.0
        }
    };
    let (pass, cut) = (clamp01(alpha_pass), clamp01(alpha_cut));
    prev.iter()
        .zip(curr.iter())
        .map(|(&p, &c)| {
            let diff = c - p;
            if !diff.is_finite() {
                return c;
            }
            let alpha = (cut + pass * diff.abs()).clamp(0.0, 1.0);
            p + alpha * diff
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cancel::CancelToken;

    /// Every shift's difference is over the pixels both pictures hold at it:
    /// the flow is that of the plain search, blocks cut by the picture's
    /// edges and shifts that leave it included.
    #[test]
    fn block_flow_matches_the_plain_search_at_every_edge() {
        let (w, h, block, search) = (11i32, 7i32, 4i32, 5i32);
        let picture = |seed: usize| -> Vec<f32> {
            (0..(w * h * 3) as usize)
                .map(|i| ((i * seed) % 97) as f32 / 96.0)
                .collect()
        };
        let (a, b) = (picture(31), picture(53));
        let luma = |p: &[f32], x: i32, y: i32| {
            let i = ((y * w + x) * 3) as usize;
            (p[i] + p[i + 1] + p[i + 2]) / 3.0
        };
        let mut want = Vec::new();
        for cy in (block / 2..h).step_by(block as usize) {
            for cx in (block / 2..w).step_by(block as usize) {
                let mut best = (f32::INFINITY, 0, 0, 0);
                for dy in -search.min(h - 1)..=search.min(h - 1) {
                    for dx in -search.min(w - 1)..=search.min(w - 1) {
                        let (mut sum, mut count) = (0.0f32, 0);
                        for y in cy - block / 2..cy - block / 2 + block {
                            for x in cx - block / 2..cx - block / 2 + block {
                                let inside = |x, y| (0..w).contains(&x) && (0..h).contains(&y);
                                if inside(x, y) && inside(x + dx, y + dy) {
                                    sum += (luma(&a, x, y) - luma(&b, x + dx, y + dy)).abs();
                                    count += 1;
                                }
                            }
                        }
                        if count == 0 {
                            continue;
                        }
                        let found = (sum / count as f32, dx.abs() + dy.abs(), dx, dy);
                        if found < best {
                            best = found;
                        }
                    }
                }
                want.push([best.2, best.3]);
            }
        }
        let got = block_flow(
            &a,
            &b,
            w as u32,
            h as u32,
            block as u32,
            search,
            2,
            Cancel::NONE,
        );
        assert_eq!(got.unwrap(), want);
    }

    /// A radius or search far past the picture is the whole picture, not an
    /// overflow or an allocation of that size.
    #[test]
    fn a_huge_radius_searches_the_legal_placements() {
        // A 3×3 cross whose top-left is (4, 2) in an 8×8 frame of zeros.
        let template = [0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 0.0, 1.0, 0.0];
        let mut frame = vec![0.0f32; 64];
        for (i, v) in template.iter().enumerate() {
            frame[(2 + i / 3) * 8 + 4 + i % 3] = *v;
        }
        for radius in [i32::MAX, 1_000_000_000, 8] {
            let found = track_template(
                &frame,
                8,
                8,
                &template,
                3,
                3,
                (3, 3),
                radius,
                1,
                Cancel::NONE,
            )
            .unwrap()
            .unwrap();
            assert_eq!((found.0, found.1), (5, 3), "radius {radius}");
        }
        // `b` is `a` moved one pixel right, its first column new.
        let a: Vec<f32> = (0..64).flat_map(|p| [p as f32 / 64.0; 3]).collect();
        let b: Vec<f32> = (0..64)
            .flat_map(|p| {
                let v = if p % 8 == 0 {
                    10.0
                } else {
                    (p - 1) as f32 / 64.0
                };
                [v; 3]
            })
            .collect();
        let flow = block_flow(&a, &b, 8, 8, 8, i32::MAX, 1, Cancel::NONE).unwrap();
        assert_eq!(flow, vec![[1, 0]]);
    }

    /// A deterministic stereo signal: no randomness, no clock.
    fn stereo(frames: usize, rate: u32) -> AudioBuffer {
        let mut samples = Vec::with_capacity(frames * 2);
        for f in 0..frames {
            for ci in 0..2usize {
                let v = ((f * 37 + ci * 17) % 89) as f32;
                samples.push((v - 44.0) / 44.0 * 0.75);
            }
        }
        AudioBuffer {
            samples,
            channels: 2,
            sample_rate: rate,
        }
    }

    fn constant(frames: usize, value: f32) -> AudioBuffer {
        AudioBuffer {
            samples: vec![value; frames * 2],
            channels: 2,
            sample_rate: 48_000,
        }
    }

    fn block(buf: &AudioBuffer, first: usize, frames: usize) -> AudioBuffer {
        let ch = buf.channels as usize;
        AudioBuffer {
            samples: buf.samples[first * ch..(first + frames) * ch].to_vec(),
            channels: buf.channels,
            sample_rate: buf.sample_rate,
        }
    }

    fn bits(samples: &[f32]) -> Vec<u32> {
        samples.iter().map(|s| s.to_bits()).collect()
    }

    #[test]
    fn biquad_with_state_split_equals_whole_for_every_kind() {
        let src = stereo(2048, 48_000);
        let kinds = [
            BiquadKind::LowPass {
                fc_hz: 1000.0,
                q: 0.707,
            },
            BiquadKind::HighPass {
                fc_hz: 200.0,
                q: 0.707,
            },
            BiquadKind::Peaking {
                fc_hz: 1000.0,
                gain_db: 6.0,
                q: 1.0,
            },
            BiquadKind::LowShelf {
                fc_hz: 300.0,
                gain_db: 4.0,
                s: 1.0,
            },
            BiquadKind::HighShelf {
                fc_hz: 3000.0,
                gain_db: -3.0,
                s: 1.0,
            },
        ];
        for kind in kinds {
            let params = BiquadParams { kind };
            let mut whole = src.clone();
            biquad_with_state(
                &mut whole,
                params,
                &mut BiquadState::default(),
                Cancel::NONE,
            )
            .unwrap();
            // The zero-state wrapper is the fresh-state call.
            let mut wrapped = src.clone();
            biquad(&mut wrapped, params).unwrap();
            assert_eq!(bits(&wrapped.samples), bits(&whole.samples), "{kind:?}");

            for split in [1usize, 17, 1023] {
                let mut state = BiquadState::default();
                let mut first = block(&src, 0, split);
                let mut second = block(&src, split, 2048 - split);
                biquad_with_state(&mut first, params, &mut state, Cancel::NONE).unwrap();
                biquad_with_state(&mut second, params, &mut state, Cancel::NONE).unwrap();
                let mut joined = first.samples;
                joined.extend_from_slice(&second.samples);
                assert_eq!(
                    bits(&joined),
                    bits(&whole.samples),
                    "{kind:?} split {split}"
                );
            }
        }
    }

    #[test]
    fn an_empty_biquad_block_leaves_the_state_unchanged() {
        let state = BiquadState {
            x1: vec![0.1, -0.2],
            x2: vec![0.3, 0.4],
            y1: vec![-0.5, 0.6],
            y2: vec![0.7, -0.8],
        };
        let mut held = state.clone();
        let mut empty = AudioBuffer {
            samples: Vec::new(),
            channels: 2,
            sample_rate: 48_000,
        };
        biquad_with_state(
            &mut empty,
            BiquadParams {
                kind: BiquadKind::LowPass {
                    fc_hz: 1000.0,
                    q: 0.707,
                },
            },
            &mut held,
            Cancel::NONE,
        )
        .unwrap();
        assert_eq!(held, state);
        assert!(empty.samples.is_empty());

        // A state sized for the wrong channel count is refused by field.
        let mut wrong = BiquadState {
            x1: vec![0.0],
            x2: vec![0.0, 0.0],
            y1: vec![0.0, 0.0],
            y2: vec![0.0, 0.0],
        };
        let mut buf = stereo(4, 48_000);
        let err = biquad_with_state(
            &mut buf,
            BiquadParams {
                kind: BiquadKind::LowPass {
                    fc_hz: 1000.0,
                    q: 0.707,
                },
            },
            &mut wrong,
            Cancel::NONE,
        )
        .unwrap_err();
        assert!(matches!(err, PixlError::InvalidRequest { .. }), "{err:?}");
    }

    #[test]
    fn duck_with_state_carries_the_follower_gain_across_the_split() {
        // A sidechain burst straddling frame 1024 under a constant mix.
        let mut side_samples = vec![0.0f32; 2048 * 2];
        for s in &mut side_samples[500 * 2..1500 * 2] {
            *s = 1.0;
        }
        let side = AudioBuffer {
            samples: side_samples,
            channels: 2,
            sample_rate: 48_000,
        };
        let mix = constant(2048, 0.5);

        // One thread and four give the same bits.
        let [via_one, via_state] = [1, 4].map(|threads| {
            duck_with_state(
                &mix,
                &side,
                -20.0,
                4.0,
                0.01,
                0.05,
                &mut DuckState::default(),
                threads,
                Cancel::NONE,
            )
            .unwrap()
        });
        assert_eq!(bits(&via_one.samples), bits(&via_state.samples));

        // First half: the follower has fallen toward the burst's target.
        let mut state = DuckState::default();
        let first = duck_with_state(
            &block(&mix, 0, 1024),
            &side,
            -20.0,
            4.0,
            0.01,
            0.05,
            &mut state,
            2,
            Cancel::NONE,
        )
        .unwrap();
        assert_eq!(first.samples.len(), 1024 * 2);
        let carried = state.gain;
        assert!(
            (0.55..0.9).contains(&carried),
            "the burst should have pulled the gain down, got {carried}"
        );

        // Second block, against a silent sidechain and a slow release:
        // its first frame starts from the carried gain, moved only by
        // one release step toward 1. This asserts gain continuity
        // specifically — not equality with the whole call, whose
        // call-local ±5 ms windows neither truncate nor rebase at the
        // split the way a chunked caller's do (see `DuckState`).
        let silent = constant(64, 0.0);
        let second_mix = constant(64, 0.5);
        let second = duck_with_state(
            &second_mix,
            &silent,
            -20.0,
            4.0,
            0.01,
            1.0,
            &mut state,
            2,
            Cancel::NONE,
        )
        .unwrap();
        let release = 1.0 - (-1.0f64 / 48_000.0).exp();
        let expected_gain = carried + release * (1.0 - carried);
        assert_eq!(
            second.samples[0].to_bits(),
            (0.5f32 * expected_gain as f32).to_bits()
        );
        assert!(state.gain > carried && state.gain < carried + 0.001 && state.gain < 1.0);
    }

    #[test]
    fn mix_phase_split_equals_whole_48k_to_44k1() {
        let src = stereo(480, 48_000);
        let mut whole_phase = MixPhase::default();
        let whole = mix(
            std::slice::from_ref(&src),
            &[1.0],
            2,
            44_100,
            &mut whole_phase,
            2,
            Cancel::NONE,
        )
        .unwrap();
        assert_eq!(whole.samples.len(), 441 * 2);
        assert_eq!(whole_phase.frame, 441.0);

        // 160 + 320 source frames are exact multiples of the 147/160
        // rate ratio, so the split lengths sum to the whole length and
        // the carried phase lands every later position exactly.
        let mut phase = MixPhase::default();
        let first = mix(
            &[block(&src, 0, 160)],
            &[1.0],
            2,
            44_100,
            &mut phase,
            2,
            Cancel::NONE,
        )
        .unwrap();
        assert_eq!(phase.frame, 147.0);
        let second = mix(
            &[block(&src, 160, 320)],
            &[1.0],
            2,
            44_100,
            &mut phase,
            4,
            Cancel::NONE,
        )
        .unwrap();
        assert_eq!(phase.frame, 441.0);
        let mut joined = first.samples;
        joined.extend_from_slice(&second.samples);
        assert_eq!(bits(&joined), bits(&whole.samples));
    }

    #[test]
    fn peaks_are_thread_invariant_and_the_kernels_stop_when_cancelled() {
        let buf = stereo(5000, 48_000);
        let one = waveform_peaks(&buf, 64, 1, Cancel::NONE).unwrap();
        let many = waveform_peaks(&buf, 64, 4, Cancel::NONE).unwrap();
        assert_eq!(one, many);

        let params = BiquadParams {
            kind: BiquadKind::LowPass {
                fc_hz: 1000.0,
                q: 0.707,
            },
        };
        let token = CancelToken::new();
        token.cancel();
        let cancelled = Cancel::of(Some(&token));

        assert!(matches!(
            waveform_peaks(&buf, 64, 2, cancelled),
            Err(PixlError::Cancelled { .. })
        ));

        let mut phase = MixPhase::default();
        assert!(matches!(
            mix(
                std::slice::from_ref(&buf),
                &[1.0],
                2,
                44_100,
                &mut phase,
                2,
                cancelled
            ),
            Err(PixlError::Cancelled { .. })
        ));
        assert_eq!(phase.frame, 0.0);

        let mut duck_state = DuckState::default();
        assert!(matches!(
            duck_with_state(
                &buf,
                &buf,
                -20.0,
                4.0,
                0.01,
                0.05,
                &mut duck_state,
                2,
                cancelled
            ),
            Err(PixlError::Cancelled { .. })
        ));
        assert_eq!(duck_state, DuckState::default());

        // Past one 4096-frame chunk, so the chunk check is what stops it
        // (here already set before the first chunk).
        let mut long = stereo(8192, 48_000);
        let before = long.clone();
        let mut biquad_state = BiquadState::default();
        assert!(matches!(
            biquad_with_state(&mut long, params, &mut biquad_state, cancelled),
            Err(PixlError::Cancelled { .. })
        ));
        assert_eq!(bits(&long.samples), bits(&before.samples));
        assert_eq!(biquad_state, BiquadState::default());
    }
}
