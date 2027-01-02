//! Video timelines: exact rational time, clips and tracks, keyframed
//! parameters, and one pure lowering — a frame at a stated time is the
//! graph rendered at that time (`crate::graph::lower::timeline`).
//!
//! The model is adapted, honestly and in PIXL's idiom, from
//! storytold/filmcraft: `crates/time` (there a thin re-export of
//! craft-libs' exact tick time and timecode formatting; here exact
//! rational seconds, below), `crates/edit` (the Premiere-style edit
//! algebra: split, regular/ripple trim, roll, all "validate first or
//! leave the sequence untouched" — here edits are pure functions
//! returning a new [`Timeline`], as PIXL requests state rather than
//! mutate), `crates/project` (tracks, items, transitions as data) and
//! `crates/render`/`crates/export` (render-at-a-time, export as a frame
//! sequence plus a manifest).
//!
//! PIXL's differences, stated rather than inherited:
//!
//! - **PIXL demuxes nothing and sniffs no media container.** A moving
//!   clip's frames come from a caller-supplied [`FrameSource`] — a trait
//!   object beside the timeline, exactly as a decoder is brought
//!   (not serde; a preset refuses it by name). The host demuxes and
//!   decodes (ffmpeg or whatever it already uses) and hands PIXL one
//!   decoded [`Image`] per asked source time.
//! - **Rendering is a pure function of (timeline, at)** → one frame.
//!   There is no playback clock, no thread pool and no cache in here.
//! - **Encoding and muxing are the host's.** Export here is a frame plan
//!   (`graph::lower::timeline::frame_times`) plus an [`ExportManifest`];
//!   turning frames into a movie is outside this module, because a silent
//!   colour conversion to 8-bit PNG would be exactly the unstatable
//!   approximation PIXL refuses elsewhere.
//! - **Transitions do not overlap clips** (v1). Clips on a track are
//!   sorted and non-overlapping, so a crossfade cannot blend two
//!   neighbours; a transition ramps *this* clip's opacity (and, for a
//!   dip, a solid colour layer under it), or wipes, slides or zooms it.
//!
//! ## Time conventions (stated, chosen once)
//!
//! - [`Rational`] is normalised: `den > 0`, reduced by the gcd, zero is
//!   `0/1`. Equality and order are by value.
//! - [`Time`] is CMTime-like: `ticks / timescale` seconds, `timescale > 0`
//!   (validated at the timeline, not in the constructors — PIXL validates
//!   at the request). Order is by value across timescales.
//! - [`Time::frame_index`] rounds to the **nearest frame, ties away from
//!   zero**.
//! - Drop-frame timecode ([`timecode`]) numbers counts
//!   at the nominal rate (30 or 60) and skips frame *numbers* `0..drop-1`
//!   at the start of every minute except every tenth minute — 2 numbers
//!   at 29.97, 4 at 59.94. It applies only to [`FrameRate::FPS_30000_1001`]
//!   and [`FrameRate::FPS_5994`]; `drop = true` at any other rate is the
//!   non-drop numbering.
//!   Note the consequence: real frame 1800 at 29.97 is `00:01:00:02` —
//!   the first minute carries 1800 numbered frames, because dropping
//!   numbers is how a 29.97 stream's labels stay near wall-clock time.
//!
//! ## Frame sources (colour stated, no bridge)
//!
//! A [`ClipSource::Frames`] clip asks its provider for one decoded
//! [`Image`] at the computed source time. The graph's `FrameSourceRead`
//! node ingests that picture directly into linear PixlRGB through the
//! same pipeline as a still: it stays `f32` in memory, with no PNG
//! encode/decode bridge and no quantisation. Every frame must state its
//! colour (an ICC profile or CICP in its metadata); a frame that states
//! neither is refused by the node, never assumed sRGB.

use std::sync::Arc;

use pixl_audio::unit::FadeShape;

use crate::color::grade::Grade;
use crate::color::mask::RasterRef;
use crate::document::{LayerTransform, TextFont, finite};
use crate::error::PixlError;
use crate::image::Image;
use crate::request::Resampler;

pub use crate::time::*;

// ── Animation ──────────────────────────────────────────────────────────────

/// How a keyframe segment eases between its keys.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Easing {
    /// Constant rate from one key to the next.
    Linear,
    /// Starts and ends at rest (`3u² − 2u³`).
    Smoothstep,
    /// Cubic: slow at both ends, faster in the middle than `Smoothstep`.
    EaseInOutCubic,
    /// Cubic: fast at first, slowing to rest.
    EaseOutCubic,
}

impl Easing {
    /// `apply(u)` for `u` in `0..=1` (clamped outside it).
    pub fn apply(self, u: f32) -> f32 {
        let u = u.clamp(0.0, 1.0);
        match self {
            Easing::Linear => u,
            Easing::Smoothstep => u * u * (3.0 - 2.0 * u),
            Easing::EaseInOutCubic => {
                if u < 0.5 {
                    4.0 * u * u * u
                } else {
                    let v = -2.0 * u + 2.0;
                    1.0 - v * v * v / 2.0
                }
            }
            Easing::EaseOutCubic => {
                let v = 1.0 - u;
                1.0 - v * v * v
            }
        }
    }
}

/// Linear interpolation, the one operation an animated value needs.
/// Implemented for the scalars a timeline animates: `f32`, `[f32; 2]`
/// (an offset) and `[f32; 3]` (a colour).
pub trait Lerp: Copy {
    /// The value a fraction `u` of the way from `a` to `b`: `a` at 0, `b` at 1.
    fn lerp(a: Self, b: Self, u: f32) -> Self;
}

impl Lerp for f32 {
    fn lerp(a: f32, b: f32, u: f32) -> f32 {
        a + (b - a) * u
    }
}

impl Lerp for [f32; 2] {
    fn lerp(a: [f32; 2], b: [f32; 2], u: f32) -> [f32; 2] {
        [f32::lerp(a[0], b[0], u), f32::lerp(a[1], b[1], u)]
    }
}

impl Lerp for [f32; 3] {
    fn lerp(a: [f32; 3], b: [f32; 3], u: f32) -> [f32; 3] {
        [
            f32::lerp(a[0], b[0], u),
            f32::lerp(a[1], b[1], u),
            f32::lerp(a[2], b[2], u),
        ]
    }
}

/// One key of an animated parameter. `easing` governs the segment that
/// *leaves* this key (the segment to the next key).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Keyframe<T> {
    /// When the value is reached.
    pub at: Time,
    /// The value at that time, in the unit of the parameter animated.
    pub value: T,
    /// The easing of the segment leaving this key.
    pub easing: Easing,
}

/// A keyframed parameter over timeline time. Keys are not checked by
/// construction; a timeline validates them (strictly increasing times)
/// at the request, as everywhere in PIXL.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Track<T: Lerp> {
    /// At least one key, their times strictly increasing; held before the first and after the last.
    pub keys: Vec<Keyframe<T>>,
}

impl<T: Lerp> Track<T> {
    /// The value at `t`: before the first key, the first value (clamped,
    /// never extrapolated); after the last, the last; between keys,
    /// interpolated with the **left** key's easing. `None` only for an
    /// empty track.
    pub fn sample(&self, t: Time) -> Option<T> {
        let first = self.keys.first()?;
        if t <= first.at {
            return Some(first.value);
        }
        let last = self.keys.last().unwrap_or(first);
        if t >= last.at {
            return Some(last.value);
        }
        // Segment i: keys[i].at <= t < keys[i+1].at (times increasing in
        // a validated track; an unvalidated one still answers by search).
        let mut i = 0;
        while i + 1 < self.keys.len() && self.keys[i + 1].at <= t {
            i += 1;
        }
        let a = self.keys[i];
        let b = self.keys[i + 1];
        let span = (b.at - a.at).to_f64();
        let u = if span > 0.0 {
            ((t - a.at).to_f64() / span) as f32
        } else {
            0.0
        };
        Some(T::lerp(a.value, b.value, a.easing.apply(u)))
    }

    fn validate(&self, field: &str) -> Result<(), PixlError> {
        if self.keys.is_empty() {
            return Err(PixlError::invalid(
                field,
                "an animated track needs at least one key — state Constant for a fixed value",
            ));
        }
        for (i, k) in self.keys.iter().enumerate() {
            k.at.validate(&format!("{field}.keys[{i}].at"))?;
            if i > 0 && k.at <= self.keys[i - 1].at {
                return Err(PixlError::invalid(
                    &format!("{field}.keys[{i}].at"),
                    "key times must be strictly increasing",
                ));
            }
        }
        Ok(())
    }
}

/// A parameter that is either fixed or animated over timeline time.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Param<T: Lerp> {
    /// One value throughout.
    Constant(T),
    /// A value that moves between keys.
    Animated(Track<T>),
}

// ── Frame source ───────────────────────────────────────────────────────────

/// Where a moving clip's frames come from: the host demuxes and decodes
/// (PIXL never sniffs a media container), and answers one decoded
/// [`Image`] per source time asked. Each frame must state its colour in
/// its own metadata (an ICC profile or CICP): the graph's
/// `FrameSourceRead` node ingests it through the shared pipeline into
/// linear PixlRGB and refuses an untagged frame, never assuming sRGB.
/// Frames are consumed in memory at their own depth and channels; there
/// is no PNG encode/decode bridge.
pub trait FrameSource: Send + Sync {
    /// The picture at `source_time`, stating its own colour.
    fn frame(&self, source_time: Time) -> Result<Image, PixlError>;
    /// The source's length.
    fn duration(&self) -> Time;
}

/// The text a JSON `{"Frames": …}` read without its provider is refused
/// with.
pub const FRAMES_NEEDS_PROVIDER: &str =
    "a Frames clip needs its FrameSource attached beside the timeline; a preset can't carry one";

fn frames_tag<S: serde::Serializer>(_: &Arc<dyn FrameSource>, s: S) -> Result<S::Ok, S::Error> {
    s.serialize_unit()
}

fn frames_unattached<'de, D: serde::Deserializer<'de>>(
    d: D,
) -> Result<Arc<dyn FrameSource>, D::Error> {
    <serde::de::IgnoredAny as serde::Deserialize>::deserialize(d)?;
    Err(serde::de::Error::custom(FRAMES_NEEDS_PROVIDER))
}

// ── Timeline model ─────────────────────────────────────────────────────────

/// A whole video timeline: a canvas, a frame rate, video tracks
/// (index 0 at the bottom) and audio tracks (modelled and validated
/// here; rendering their PCM is a sibling concern, not this module's).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Timeline {
    /// The canvas width in pixels, at least 1.
    pub width: u32,
    /// The canvas height in pixels, at least 1.
    pub height: u32,
    /// Frames per second, above 0.
    pub fps: FrameRate,
    /// At least one, bottom first.
    pub video_tracks: Vec<VideoTrack>,
    /// The sound, mixed together.
    pub audio_tracks: Vec<AudioTrack>,
}

/// One video track: its clips in time order, composited above the
/// tracks below it. `grade`, when stated, is applied as adjustment
/// layer(s) on top of this track's active clip (each grade layer in
/// turn), after the clips and before the tracks above.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VideoTrack {
    /// For the host; the render never reads it.
    pub name: String,
    /// A disabled track paints nothing.
    pub disabled: bool,
    /// A grade over the track's picture; `None` for none.
    pub grade: Option<Grade>,
    /// Sorted by start and not overlapping.
    pub clips: Vec<Clip>,
}

/// One clip on a video track. The source segment it plays is
/// `trim_start` and as long as the speed reads over `duration`;
/// `duration` is timeline time. State `speed` as a constant `1/1`
/// explicitly — PIXL has no defaults to fill in for you.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Clip {
    /// Carried into reports so a host can match a line to its clip.
    /// Never required to be unique, may be empty.
    pub name: String,
    /// What the clip shows.
    pub source: ClipSource,
    /// Timeline time the clip starts (must be `>= 0`).
    pub start: Time,
    /// Timeline duration (`> 0`).
    pub duration: Time,
    /// Source time of the segment's low end (`>= 0`).
    pub trim_start: Time,
    /// Playback rate within the segment (`> 0` all along). `2/1` plays the
    /// segment in half the timeline duration; a ramp's keys are at clip time,
    /// 0 at the clip's start, whichever way it plays.
    pub speed: Speed,
    /// What a source time between two frames shows (a `Frames` source; the
    /// others hold still).
    pub between: Between,
    /// Play the segment backwards: at the clip's first instant the
    /// source shows the segment's high end, at its last, the low end.
    pub reverse: bool,
    /// Hold the source at this source time once playback reaches it
    /// (forward: source times past it clamp to it; reverse: times
    /// before it clamp to it). The clip still ends at `start+duration`.
    /// Must lie within the played segment.
    pub freeze_at: Option<Time>,
    /// `0..=1` at every key (validated), sampled at the render time.
    pub opacity: Param<f32>,
    /// Document-pixel offset of the clip's picture, sampled at the
    /// render time.
    pub offset: Param<[f32; 2]>,
    /// Ramp in over this duration at the clip's head (see the module
    /// docs: it does not overlap a neighbour).
    pub transition_in: Option<Transition>,
    /// Ramp out over this duration at the clip's tail.
    pub transition_out: Option<Transition>,
}

impl Clip {
    /// The clip's timeline end.
    pub fn end(&self) -> Time {
        self.start + self.duration
    }

    /// The low end of the played source segment.
    fn segment_low(&self) -> Time {
        self.trim_start
    }

    /// The high end of the played source segment.
    fn segment_high(&self) -> Time {
        self.trim_start + self.speed.passed(self.duration)
    }

    /// The source time shown at timeline time `t` (the clip must cover
    /// `t`; the arithmetic itself does not check). Forward:
    /// `trim_start` and what the speed read since `start`. Reverse: the
    /// segment's high end less that. `freeze_at` clamps
    /// the result to it, from the side playback approaches it.
    pub fn source_time_at(&self, t: Time) -> Time {
        let local = t - self.start;
        let mut src = if self.reverse {
            self.segment_high() - self.speed.passed(local)
        } else {
            self.trim_start + self.speed.passed(local)
        };
        if let Some(f) = self.freeze_at {
            src = if self.reverse {
                src.clamped(f, self.segment_high())
            } else {
                src.clamped(self.segment_low(), f)
            };
        }
        src
    }
}

/// Where a clip's picture comes from.
#[derive(Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum ClipSource {
    /// A still picture file (the document's image layer reads it as it
    /// reads any overlay: its own profile, else sRGB). A still holds
    /// any source time, so no duration is checked against it.
    Still(RasterRef),
    /// Decoded frames from the host's provider, at the computed source
    /// times (see [`FrameSource`] and the module's frame-source note: each
    /// frame must state its colour, with no PNG bridge). In JSON it is
    /// `{"Frames": null}` and reading it back is refused: a Frames clip
    /// needs its FrameSource attached beside the timeline.
    #[serde(serialize_with = "frames_tag", deserialize_with = "frames_unattached")]
    #[cfg_attr(feature = "schema", schemars(with = "()"))]
    Frames(Arc<dyn FrameSource>),
    /// A line of text at `at` in document pixels. `colour` is linear
    /// PixlRGB, as every document colour is. `font` is stated:
    /// `TextFont::Resource { key, fallback_fonts }` naming
    /// `Resources::fonts`.
    Title {
        /// The characters; `'
        /// '` breaks the line.
        text: String,
        /// The top-left of the first glyph's em box, in canvas pixels.
        at: [f32; 2],
        /// The em size in pixels.
        size_px: f32,
        /// Linear PixlRGB.
        colour: [f32; 3],
        /// The single-stroke font.
        font: TextFont,
    },
}

impl std::fmt::Debug for ClipSource {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ClipSource::Still(r) => f.debug_tuple("Still").field(r).finish(),
            ClipSource::Frames(_) => write!(f, "Frames(<provider>)"),
            ClipSource::Title {
                text,
                at,
                size_px,
                colour,
                font,
            } => f
                .debug_struct("Title")
                .field("font", font)
                .field("text", text)
                .field("at", at)
                .field("size_px", size_px)
                .field("colour", colour)
                .finish(),
        }
    }
}

/// A transition at one end of a clip. V1 kinds only: `Crossfade` (this
/// clip ramps over/under its absence) and `DipToColour` (the colour is
/// full at the transition's outer end and gone at its inner end, under
/// the ramping clip).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Transition {
    /// What the transition does.
    pub kind: TransitionKind,
    /// `> 0` and at most the clip's duration.
    pub duration: Time,
}

/// How one end of a clip comes in or goes out.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum TransitionKind {
    /// The clip's alpha ramps from or to nothing.
    Crossfade,
    /// Linear PixlRGB, as every document colour is.
    DipToColour([f32; 3]),
    /// An edge crosses the canvas along `degrees` (0 from the left, 90 from the
    /// top), `softness` pixels wide (at least 0; under one it is one), and
    /// the clip shows behind it. At a tail the edge runs back.
    Wipe {
        /// Which way the edge runs: 0 from the left, 90 from the top.
        degrees: f32,
        /// The edge's width in pixels, at least 0.
        softness: f32,
    },
    /// The clip comes in from `side` whole, and at a tail leaves by it. Two
    /// clips on two tracks that slide by opposite sides at once are a push.
    Slide {
        /// The side of the canvas.
        side: Side,
    },
    /// The clip grows from `scale` times its size (above 0) about the canvas's
    /// centre as it fades in, and at a tail goes back. `Ai` is refused.
    Zoom {
        /// The starting share of the clip's size, above 0.
        scale: f32,
        /// The kernel the scaled picture is read with.
        resampler: Resampler,
    },
}

/// A side of the canvas.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Side {
    /// The left side.
    Left,
    /// The right side.
    Right,
    /// The top side.
    Top,
    /// The bottom side.
    Bottom,
}

/// What a moving clip shows between two frames of its source.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Between {
    /// Whatever its `FrameSource` answers for that time.
    Asked,
    /// A frame made from its two neighbours by the motion between them (the
    /// graph's `FlowFrames`).
    Flow {
        /// The source's own frame rate.
        rate: FrameRate,
        /// The side of the blocks matched, in pixels (1–256).
        block: u32,
        /// The farthest a block may have moved, in pixels (0–256).
        search: u32,
    },
}

/// One audio track: modelled and validated here (a sibling module
/// renders the PCM). Gain may exceed 1 (amplification); it must be
/// finite and `>= 0`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AudioTrack {
    /// For the host; the render never reads it.
    pub name: String,
    /// A disabled track is silent.
    pub disabled: bool,
    /// Sorted by start and not overlapping.
    pub clips: Vec<AudioClip>,
}

/// One piece of sound on an audio track.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AudioClip {
    /// The key of the clip's PCM in `Resources::audio_sources`.
    pub id: String,
    /// Where the clip starts on the timeline, at least 0.
    pub start: Time,
    /// How long it plays on the timeline, above 0.
    pub duration: Time,
    /// Where in the source it begins, at least 0.
    pub trim_start: Time,
    /// As a [`Clip`]'s.
    pub speed: Speed,
    /// Whether the pitch follows the speed or is kept.
    #[cfg_attr(feature = "schema", schemars(with = "String"))]
    pub pitch: pixl_audio::unit::ClipPitch,
    /// A linear factor, finite and at least 0 (1 leaves the level).
    pub gain: Param<f32>,
    /// A ramp up from silence over this long at the start; `None` for none.
    pub fade_in: Option<Time>,
    /// A ramp down to silence over this long at the end; `None` for none.
    pub fade_out: Option<Time>,
    /// How both ramps run. With `EqualPower` they may not overlap.
    pub fade_shape: FadeShape,
}

/// What is on a track at one time: the clip, its source time and its
/// local (clip-relative) time. See [`Clip::source_time_at`] for the
/// source-time arithmetic, freeze included.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ClipAt {
    pub clip_index: usize,
    pub source_time: Time,
    pub local: Time,
}

/// The clip on `track` covering `t` (`start <= t < start+duration`), if
/// any. A disabled track still answers — `clip_at` is a question about
/// the model; rendering is what a disabled track refuses.
pub fn clip_at(track: &VideoTrack, t: Time) -> Option<ClipAt> {
    let idx = track
        .clips
        .iter()
        .position(|c| t >= c.start && t < c.end())?;
    let c = &track.clips[idx];
    Some(ClipAt {
        clip_index: idx,
        source_time: c.source_time_at(t),
        local: t - c.start,
    })
}

// ── Validation ─────────────────────────────────────────────────────────────

fn range_param(field: &str, v: f32) -> Result<(), PixlError> {
    if !(0.0..=1.0).contains(&v) || !v.is_finite() {
        return Err(PixlError::invalid(
            field,
            format!("must be finite and within 0..=1, got {v}"),
        ));
    }
    Ok(())
}

fn validate_opacity(p: &Param<f32>, field: &str) -> Result<(), PixlError> {
    match p {
        Param::Constant(v) => range_param(field, *v),
        Param::Animated(tr) => {
            tr.validate(field)?;
            for (i, k) in tr.keys.iter().enumerate() {
                range_param(&format!("{field}.keys[{i}].value"), k.value)?;
            }
            Ok(())
        }
    }
}

fn validate_offset(p: &Param<[f32; 2]>, field: &str) -> Result<(), PixlError> {
    match p {
        Param::Constant(v) => {
            for (i, x) in v.iter().enumerate() {
                finite(format_args!("{field}[{i}]"), *x)?;
            }
            Ok(())
        }
        Param::Animated(tr) => {
            tr.validate(field)?;
            for (i, k) in tr.keys.iter().enumerate() {
                for j in 0..2 {
                    finite(format_args!("{field}.keys[{i}].value[{j}]"), k.value[j])?;
                }
            }
            Ok(())
        }
    }
}

fn validate_transition(tr: &Transition, clip_duration: Time, field: &str) -> Result<(), PixlError> {
    tr.duration.validate(&format!("{field}.duration"))?;
    if tr.duration.to_rational().num <= 0 {
        return Err(PixlError::invalid(
            &format!("{field}.duration"),
            "a transition duration must be greater than 0",
        ));
    }
    if tr.duration > clip_duration {
        return Err(PixlError::invalid(
            &format!("{field}.duration"),
            format!(
                "a transition ({ }s) cannot exceed its clip's duration ({}s)",
                tr.duration.to_f64(),
                clip_duration.to_f64()
            ),
        ));
    }
    if let TransitionKind::DipToColour(c) = tr.kind {
        for (i, x) in c.iter().enumerate() {
            if !x.is_finite() {
                return Err(PixlError::invalid(
                    &format!("{field}.kind[{i}]"),
                    format!("dip colour must be finite, got {x}"),
                ));
            }
        }
    }
    Ok(())
}

fn validate_clip(c: &Clip, field: &str) -> Result<(), PixlError> {
    c.start.validate(&format!("{field}.start"))?;
    c.duration.validate(&format!("{field}.duration"))?;
    c.trim_start.validate(&format!("{field}.trim_start"))?;
    if c.start.to_rational().num < 0 {
        return Err(PixlError::invalid(
            &format!("{field}.start"),
            "a clip cannot start before time zero",
        ));
    }
    if c.duration.to_rational().num <= 0 {
        return Err(PixlError::invalid(
            &format!("{field}.duration"),
            "a clip duration must be greater than 0",
        ));
    }
    if c.trim_start.to_rational().num < 0 {
        return Err(PixlError::invalid(
            &format!("{field}.trim_start"),
            "a trim start cannot be before the source's zero",
        ));
    }
    c.speed.validate_forward(&format!("{field}.speed"))?;
    if let Some(f) = c.freeze_at {
        f.validate(&format!("{field}.freeze_at"))?;
        if f < c.segment_low() || f > c.segment_high() {
            return Err(PixlError::invalid(
                &format!("{field}.freeze_at"),
                format!(
                    "freeze point {}s lies outside the played segment ({}s..={}s)",
                    f.to_f64(),
                    c.segment_low().to_f64(),
                    c.segment_high().to_f64()
                ),
            ));
        }
    }
    validate_opacity(&c.opacity, &format!("{field}.opacity"))?;
    validate_offset(&c.offset, &format!("{field}.offset"))?;
    if let Some(tr) = &c.transition_in {
        validate_transition(tr, c.duration, &format!("{field}.transition_in"))?;
    }
    if let Some(tr) = &c.transition_out {
        validate_transition(tr, c.duration, &format!("{field}.transition_out"))?;
    }
    if let ClipSource::Frames(p) = &c.source {
        let d = p.duration();
        d.validate(&format!("{field}.source.duration"))?;
        if c.segment_high() > d {
            return Err(PixlError::invalid(
                &format!("{field}.trim_start"),
                format!(
                    "the played segment ends at {}s of source time, past the {}s this FrameSource holds — shorten duration, speed or trim_start, or state a longer source",
                    c.segment_high().to_f64(),
                    d.to_f64()
                ),
            ));
        }
    }
    Ok(())
}

impl AudioClip {
    /// The clip's timeline end.
    pub fn end(&self) -> Time {
        self.start + self.duration
    }
}

fn validate_audio_clip(c: &AudioClip, field: &str) -> Result<(), PixlError> {
    c.start.validate(&format!("{field}.start"))?;
    c.duration.validate(&format!("{field}.duration"))?;
    c.trim_start.validate(&format!("{field}.trim_start"))?;
    if c.start.to_rational().num < 0 {
        return Err(PixlError::invalid(
            &format!("{field}.start"),
            "an audio clip cannot start before time zero",
        ));
    }
    if c.duration.to_rational().num <= 0 {
        return Err(PixlError::invalid(
            &format!("{field}.duration"),
            "an audio clip duration must be greater than 0",
        ));
    }
    if c.trim_start.to_rational().num < 0 {
        return Err(PixlError::invalid(
            &format!("{field}.trim_start"),
            "a trim start cannot be before the source's zero",
        ));
    }
    c.speed.validate_forward(&format!("{field}.speed"))?;
    let gain_ok = |field: &str, v: f32| -> Result<(), PixlError> {
        if !v.is_finite() || v < 0.0 {
            return Err(PixlError::invalid(
                field,
                format!("gain must be finite and at least 0 (it may exceed 1), got {v}"),
            ));
        }
        Ok(())
    };
    match &c.gain {
        Param::Constant(v) => gain_ok(&format!("{field}.gain"), *v)?,
        Param::Animated(tr) => {
            tr.validate(&format!("{field}.gain"))?;
            for (i, k) in tr.keys.iter().enumerate() {
                gain_ok(&format!("{field}.gain.keys[{i}].value"), k.value)?;
            }
        }
    }
    for (name, fade) in [("fade_in", c.fade_in), ("fade_out", c.fade_out)] {
        if let Some(f) = fade {
            f.validate(&format!("{field}.{name}"))?;
            if f.to_rational().num < 0 || f > c.duration {
                return Err(PixlError::invalid(
                    &format!("{field}.{name}"),
                    format!(
                        "a fade must lie within the clip's duration ({}s), got {}s",
                        c.duration.to_f64(),
                        f.to_f64()
                    ),
                ));
            }
        }
    }
    match (c.fade_shape, c.fade_in, c.fade_out) {
        (FadeShape::EqualPower, Some(up), Some(down)) if up + down > c.duration => {
            Err(PixlError::invalid(
                &format!("{field}.fade_out"),
                "equal-power fades may not overlap: together they outlast the clip",
            ))
        }
        (FadeShape::Linear | FadeShape::EqualPower, ..) => Ok(()),
    }
}

impl Timeline {
    /// The whole timeline, checked before any pixel is made: canvas and
    /// rate, tracks present, every clip's times, speed, parameters and
    /// transitions, clips sorted and non-overlapping on their track
    /// (this is what makes transitions non-overlapping, v1), a Frames
    /// clip's segment within its provider's duration, and the audio
    /// model. Every refusal names its field.
    pub fn validate(&self) -> Result<(), PixlError> {
        if self.width == 0 {
            return Err(PixlError::invalid("width", "must be at least 1"));
        }
        if self.height == 0 {
            return Err(PixlError::invalid("height", "must be at least 1"));
        }
        self.fps.fps.validate("fps.fps")?;
        if self.fps.fps.num <= 0 {
            return Err(PixlError::invalid(
                "fps.fps",
                format!(
                    "frame rate must be greater than 0, got {}",
                    self.fps.fps.to_f64()
                ),
            ));
        }
        if self.video_tracks.is_empty() {
            return Err(PixlError::invalid(
                "video_tracks",
                "a timeline needs at least one video track — state the tracks to render",
            ));
        }
        for (ti, track) in self.video_tracks.iter().enumerate() {
            let tf = format!("video_tracks[{ti}]");
            for (ci, c) in track.clips.iter().enumerate() {
                validate_clip(c, &format!("{tf}.clips[{ci}]"))?;
                if ci > 0 {
                    let prev = &track.clips[ci - 1];
                    if c.start < prev.end() {
                        return Err(PixlError::invalid(
                            &format!("{tf}.clips[{ci}].start"),
                            format!(
                                "clips on a track are sorted and non-overlapping: this clip starts at {}s inside the previous clip (ends {}s)",
                                c.start.to_f64(),
                                prev.end().to_f64()
                            ),
                        ));
                    }
                }
            }
        }
        for (ti, track) in self.audio_tracks.iter().enumerate() {
            let tf = format!("audio_tracks[{ti}]");
            for (ci, c) in track.clips.iter().enumerate() {
                validate_audio_clip(c, &format!("{tf}.clips[{ci}]"))?;
                if ci > 0 {
                    let prev = &track.clips[ci - 1];
                    if c.start < prev.end() {
                        return Err(PixlError::invalid(
                            &format!("{tf}.clips[{ci}].start"),
                            format!(
                                "audio clips on a track are sorted and non-overlapping: this clip starts at {}s inside the previous clip (ends {}s)",
                                c.start.to_f64(),
                                prev.end().to_f64()
                            ),
                        ));
                    }
                }
            }
        }
        Ok(())
    }
}

// ── Edits (pure: a new Timeline, or an error naming the field) ────────────

// ── Rendering ──────────────────────────────────────────────────────────────

pub(crate) fn identity_transform(offset: [f32; 2]) -> LayerTransform {
    LayerTransform {
        offset,
        scale: [1.0, 1.0],
        rotation_degrees: 0.0,
        anchor: [0.0, 0.0],
        warp: None,
    }
}

// ── Ranges and export ──────────────────────────────────────────────────────

/// One manifest line of an [`ExportManifest`]: where a frame sits and how
/// big its pixel buffer is. The host muxes the frames; this is all PIXL
/// states about the sequence, because the pixels stay [`Image`]s (no
/// silent colour conversion to a file form — see the module docs).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ManifestEntry {
    /// The frame's number at the manifest's rate.
    pub frame: i64,
    /// The frame's timecode, drop-frame at the rates that drop.
    pub timecode: String,
    /// The frame's time on the timeline.
    pub at: Time,
    /// The names of the clips playing, one per enabled video track that has one.
    pub active_clips: Vec<String>,
    /// Bytes in the frame's `Image.data`.
    pub bytes: u64,
}

/// The export manifest of a range: the rate and one entry per frame, in
/// frame order. Serde-derived (it holds no pixels), so a host can keep
/// it beside the movie it muxes.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ExportManifest {
    /// The timeline's frame rate.
    pub fps: FrameRate,
    /// In pixels.
    pub width: u32,
    /// In pixels.
    pub height: u32,
    /// One per frame, in frame order.
    pub entries: Vec<ManifestEntry>,
}

/// The most frames one range may state (250 s at 24 fps is already a
/// choice, not a default; a host that wants more calls per segment —
/// and the cancel token is checked between frames either way).
pub const MAX_RANGE_FRAMES: i64 = 100_000;
