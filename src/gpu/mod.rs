//! The GPU executor's surface (docs/engine/graph.md "The GPU executor";
//! Pass 116's grade path before it). A caller opens a [`GpuSession`] once
//! and names it on every graph render that places nodes on it
//! (`RenderRequest::placement`). Nothing falls back: a backend or adapter
//! that isn't there is refused by `gpu.backend` or `gpu.adapter`, a node
//! without a kernel is refused by its field, and a device that fails
//! mid-render is an error, after which the session refuses every batch.
//!
//! The surface is the same in every build. Without the `gpu` feature,
//! [`GpuSession::open`] is [`PixlError::NotImplemented`], as
//! `ModelSession::load` is without `enhance`, so no request can name a GPU
//! there.
//!
//! The kernels are data ([`spec`]: one `OpSpec` per kernel, its WGSL body,
//! template, field list and parity class); each node kind's
//! packer ([`kernels`]) turns its payload into dispatches; the executor
//! ([`exec`]) runs them on values resident on the device. The device side
//! (`device`, `--features gpu`) is wgpu compute on Metal (Apple's systems)
//! and Vulkan (Linux, Windows, Android). A platform's textures go in and out
//! through [`texture`]. Reimplemented after lightcraft's
//! GPU pipeline, not ported.

#[cfg(feature = "gpu")]
mod card;
mod dehaze;
#[cfg(feature = "gpu")]
mod device;
#[cfg(test)]
pub(crate) mod ds;
pub(crate) mod effects;
pub mod exec;
pub(crate) mod frame;
pub(crate) mod grading;
pub mod host;
pub(crate) mod kernels;
mod laplacian;
pub(crate) mod lens;
pub(crate) mod live;
pub(crate) mod mask;
pub(crate) mod master;
#[cfg(feature = "gpu")]
mod mirror;
pub(crate) mod paint;
pub mod parity;
#[cfg(feature = "gpu")]
mod pipelines;
mod plan;
#[cfg(test)]
mod prelude;
pub(crate) mod raw;
pub(crate) mod retouch;
pub(crate) mod scene;
pub(crate) mod shape;
mod spatial;
pub mod spec;
pub mod texture;

#[cfg(test)]
pub(crate) use plan::plan_grade_held;

use std::fmt;
use std::sync::Arc;
use std::time::Instant;

use crate::error::PixlError;
use spec::ParityClass;

/// Which graphics API a [`GpuSession`] runs on: the caller names its
/// platform's; one this build lacks is refused by `gpu.backend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum GpuBackend {
    /// macOS, iOS and iPadOS.
    Metal,
    /// Linux, Windows and Android.
    Vulkan,
    /// A browser's WebGPU: every kernel is WebGPU-conformant WGSL, but no
    /// wasm build exists yet, so it is refused by `gpu.backend` everywhere.
    WebGpu,
}

/// Which of the machine's adapters, when it has more than one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum GpuAdapter {
    /// The faster adapter.
    HighPerformance,
    /// The one that uses less power.
    LowPower,
}

/// The device a [`GpuSession`] opens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GpuSpec {
    /// Refused by `gpu.backend` when this build or platform lacks it.
    pub backend: GpuBackend,
    /// Refused by `gpu.adapter` when the machine has no such adapter, or
    /// only a software one.
    pub adapter: GpuAdapter,
}

/// A GPU and its kernels, opened once by the caller and named on every request
/// that runs on it. Owned by the caller, as a `ModelSession` is: PIXL keeps
/// nothing between calls but what the caller holds.
pub struct GpuSession {
    /// This session's number in the process, from 1: part of every cache
    /// key a node on it makes (two sessions' buffers are never mixed).
    pub(crate) id: u64,
    /// The adapter's name, with its backend and kind, as wgpu reports them.
    pub(crate) adapter: String,
    pub(crate) backend: GpuBackend,
    pub(crate) open_ms: f64,
    #[cfg(feature = "gpu")]
    pub(crate) dev: device::Device,
}

impl GpuSession {
    /// Open `spec`'s device. No kernel is compiled: each is when a render first
    /// needs it, which that render waits for, or ahead of it by
    /// [`GpuSession::prepare`]. Refused by `gpu.backend` or `gpu.adapter` for a device that isn't there;
    /// `NotImplemented` without the `gpu` feature.
    pub fn open(spec: GpuSpec) -> Result<Arc<GpuSession>, PixlError> {
        open_session(spec, None)
    }

    /// [`GpuSession::open`] beginning from `compiled`, the bytes an earlier
    /// session's [`GpuSession::compiled`] returned, so that the driver does not
    /// compile again what they hold. Bytes of another card, driver or engine
    /// version are no error: nothing is taken from them, and
    /// [`GpuSession::compiled_used`] says so. No sample differs either way.
    ///
    /// Refused by `compiled` for bytes that are empty, not of this format, cut
    /// short or changed, and as [`GpuSession::open`] is.
    ///
    /// # Safety
    ///
    /// `compiled` is what [`GpuSession::compiled`] returned, unchanged. It is
    /// handed to the graphics driver as compiled machine code; its SHA-256
    /// finds damage, not a forgery, so the host keeps it where nothing it does
    /// not trust can write.
    pub unsafe fn open_compiled(
        spec: GpuSpec,
        compiled: &[u8],
    ) -> Result<Arc<GpuSession>, PixlError> {
        open_session(spec, Some(compiled))
    }

    /// What the session's kernels have compiled to so far, for the host to
    /// keep and hand [`GpuSession::open_compiled`]. `None` where the backend
    /// has no such thing (Metal keeps its own on disk) or the host's device was
    /// made without `Features::PIPELINE_CACHE`.
    pub fn compiled(&self) -> Option<Vec<u8>> {
        #[cfg(feature = "gpu")]
        return self.dev.pipelines.compiled();
        #[cfg(not(feature = "gpu"))]
        return None;
    }

    /// Whether the session began from the bytes
    /// [`GpuSession::open_compiled`] was given: this engine version's, for this
    /// card and driver. What the driver then finds in them it does not say.
    pub fn compiled_used(&self) -> bool {
        #[cfg(feature = "gpu")]
        return self.dev.pipelines.compiled_used;
        #[cfg(not(feature = "gpu"))]
        return false;
    }

    /// Compile every kernel no render has needed yet, on `threads`. Renders on
    /// the session may run meanwhile, each waiting only for the kernels it
    /// needs. Refused by `threads`, or by the kernel that did not build.
    pub fn prepare(&self, threads: &crate::par::Threads) -> Result<(), PixlError> {
        threads.validate("threads")?;
        #[cfg(feature = "gpu")]
        return self.dev.pipelines.all(threads);
        #[cfg(not(feature = "gpu"))]
        return Ok(());
    }

    /// The adapter, as wgpu names it, with its backend and kind.
    pub fn adapter(&self) -> &str {
        &self.adapter
    }

    /// The graphics API the session runs on.
    pub fn backend(&self) -> GpuBackend {
        self.backend
    }

    /// How long [`GpuSession::open`] took.
    pub fn open_ms(&self) -> f64 {
        self.open_ms
    }

    /// The bytes the device binds in one buffer. A build without the `gpu`
    /// feature opens no session to ask.
    fn bound(&self) -> u64 {
        #[cfg(feature = "gpu")]
        return self.dev.max_binding;
        #[cfg(not(feature = "gpu"))]
        return 0;
    }

    /// Whether the device binds `bytes` in one buffer.
    pub(crate) fn binds(&self, bytes: u64) -> bool {
        bytes <= self.bound()
    }

    /// The longest side of a card pass's targets, in texels.
    pub(crate) fn target_side(&self) -> u32 {
        #[cfg(feature = "gpu")]
        return self.dev.max_target;
        #[cfg(not(feature = "gpu"))]
        return 0;
    }

    /// The words a kernel can count in one buffer.
    pub(crate) fn binds_words(&self) -> usize {
        (self.bound() / 4).min(u64::from(u32::MAX)) as usize
    }
}

#[cfg(feature = "gpu")]
fn open_session(spec: GpuSpec, compiled: Option<&[u8]>) -> Result<Arc<GpuSession>, PixlError> {
    device::open(spec, next_id(), compiled)
}

/// The next session's [`GpuSession::id`].
#[cfg(feature = "gpu")]
fn next_id() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

#[cfg(not(feature = "gpu"))]
fn open_session(_spec: GpuSpec, _compiled: Option<&[u8]>) -> Result<Arc<GpuSession>, PixlError> {
    Err(PixlError::NotImplemented {
        feature: "GpuSession (this build lacks the `gpu` feature)".into(),
    })
}

/// Two sessions are equal only when they are the same session.
impl PartialEq for GpuSession {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for GpuSession {}

/// A buffer on a session's device: a value resident there between nodes and
/// renders (`exec`), freed when the last holder drops it. Without the `gpu`
/// feature no buffer can be made.
pub struct GpuBuffer {
    pub(crate) session: Arc<GpuSession>,
    /// Its length in 4-byte words.
    pub(crate) floats: u64,
    #[cfg(feature = "gpu")]
    pub(crate) buffer: wgpu::Buffer,
    /// The free list of the render that made it.
    #[cfg(feature = "gpu")]
    pub(crate) home: std::sync::Weak<device::Pool>,
    #[cfg(not(feature = "gpu"))]
    pub(crate) never: std::convert::Infallible,
}

impl GpuBuffer {
    /// Its length in 4-byte words.
    pub fn floats(&self) -> u64 {
        self.floats
    }

    /// The session it lives on.
    pub fn session(&self) -> &Arc<GpuSession> {
        &self.session
    }

    /// The bytes it holds on the device: its length rounded up to its size
    /// class.
    pub(crate) fn held_bytes(&self) -> u64 {
        #[cfg(feature = "gpu")]
        return self.buffer.size();
        #[cfg(not(feature = "gpu"))]
        match self.never {}
    }
}

/// A dropped buffer's room goes back to its render's free list
/// (`device::Pool`); one that outlives the render, to its session's.
#[cfg(feature = "gpu")]
impl Drop for GpuBuffer {
    fn drop(&mut self) {
        match self.home.upgrade() {
            Some(pool) => pool.give(self.buffer.clone()),
            None => self.session.dev.release(self.buffer.clone()),
        }
    }
}

impl fmt::Debug for GpuBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuBuffer")
            .field("session", &self.session.id)
            .field("floats", &self.floats)
            .finish_non_exhaustive()
    }
}

impl fmt::Debug for GpuSession {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuSession")
            .field("adapter", &self.adapter)
            .field("backend", &self.backend)
            .finish_non_exhaustive()
    }
}

/// A kernel of the grade family (Pass 116c): the grade's ops (each an
/// [`spec::OpSpec`] of `GRADE_SPECS`), the master's guard, Dehaze and the
/// local Laplacian, all in one module working in place on an RGB buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(feature = "gpu"), allow(dead_code))] // dispatched by the device only
pub(crate) enum Kernel {
    SpaceMove,
    Primary,
    Tone,
    HslBands,
    /// The pointwise ops of wave 2, each its spec's entry.
    ChannelMatrix,
    Levels,
    Threshold,
    Posterize,
    GradientMap,
    Cdl,
    AddColour,
    Fill,
    Vibrance,
    LumaPrimary,
    Curves,
    ParametricCurve,
    /// The tone and master kernels (`master.wgsl`), each its spec's entry.
    ToneMap,
    Expand,
    PeakLimit,
    MasterHold,
    GamutCompress,
    ZeroWords,
    PeakBins,
    ReachBins,
    MasterLook,
    ProfileTone,
    Vignette,
    Grain,
    ColourGrade,
    LogWheels,
    SelectiveColour,
    Lut,
    /// The final guard (`Guard::clip`) on the guard's words.
    GuardClip,
    /// The master's guard (Pass 116d): which pixels are colours, before the
    /// first stage that runs.
    GuardMark,
    /// The master's guard after a stage: a pixel that was a colour and is
    /// not one now pulled back onto the range's edge, and counted.
    GuardStep,
    /// The guard's marks written over the working buffer as samples (1.0
    /// a colour, 0.0 not), for the tests alone.
    GuardBits,
    /// Dehaze (Pass 116e, `dehaze.wgsl`): a plane's exact box mean along
    /// its columns, and (`box_rows`) the same along its rows, then its steps
    /// in order.
    BoxRuns,
    BoxRows,
    DehazeDark,
    MinBlocks,
    MinOut,
    DehazeT,
    DehazeLuma,
    CellMeans,
    CoarseProducts,
    CoarseAb,
    GuidedUp,
    ChannelPlane,
    DehazeRecover,
    DehazeVeil,
    /// The atmospheric light's candidates (`dehaze.wgsl`): the dark channel,
    /// its patch minimum's histogram, the cut's bucket, and the pixels at or
    /// above it listed.
    LightDark,
    LightHist,
    LightCut,
    LightList,
    /// Tone's local Laplacian base (Pass 118b, `laplacian.wgsl`): the
    /// stage's luma into a plane, its range, a plane filled, a level's
    /// remap, REDUCE across and down, EXPAND across and down (the down pass
    /// taking a level's coefficient, or the collapse's sum).
    LlLuma,
    LlRange,
    LlFill,
    LlRemap,
    LlReduceX,
    LlReduceY,
    LlExpandX,
    LlExpandY,
    /// The ops that read past a pixel, Qualifier, Denoise and the ICtCp bands
    /// (`spatial.wgsl`).
    PlaneBlur,
    PictureAcross,
    PictureDown,
    EdgeRamp,
    PlaneSum,
    SharpenAdd,
    NoiseMean,
    NoiseMedian,
    NoiseBand,
    IctcpBands,
    PlaneMix,
    LocalContrast,
    Defringe,
    MotionBlur,
    Qualified,
    DerivedChannel,
    GlowKnee,
    KneeChannel,
    QualifierKey,
    /// Adjustment smoothing (`smoothing.wgsl`).
    CellRange,
    SpanRange,
    SignedLuma,
    SmoothField,
    SmoothApply,
    SmoothTransfer,
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
impl Kernel {
    /// Every kernel, in the order the device compiles them.
    pub(crate) const ALL: [Kernel; 87] = [
        Kernel::SpaceMove,
        Kernel::Primary,
        Kernel::Tone,
        Kernel::HslBands,
        Kernel::ChannelMatrix,
        Kernel::Levels,
        Kernel::Threshold,
        Kernel::Posterize,
        Kernel::GradientMap,
        Kernel::Cdl,
        Kernel::AddColour,
        Kernel::Fill,
        Kernel::Vibrance,
        Kernel::LumaPrimary,
        Kernel::Curves,
        Kernel::ParametricCurve,
        Kernel::ToneMap,
        Kernel::Expand,
        Kernel::PeakLimit,
        Kernel::MasterHold,
        Kernel::GamutCompress,
        Kernel::ZeroWords,
        Kernel::PeakBins,
        Kernel::ReachBins,
        Kernel::MasterLook,
        Kernel::ProfileTone,
        Kernel::GuardClip,
        Kernel::GuardMark,
        Kernel::GuardStep,
        Kernel::GuardBits,
        Kernel::BoxRuns,
        Kernel::BoxRows,
        Kernel::DehazeDark,
        Kernel::MinBlocks,
        Kernel::MinOut,
        Kernel::DehazeT,
        Kernel::DehazeLuma,
        Kernel::CellMeans,
        Kernel::CoarseProducts,
        Kernel::CoarseAb,
        Kernel::GuidedUp,
        Kernel::ChannelPlane,
        Kernel::DehazeRecover,
        Kernel::DehazeVeil,
        Kernel::LightDark,
        Kernel::LightHist,
        Kernel::LightCut,
        Kernel::LightList,
        Kernel::LlLuma,
        Kernel::LlRange,
        Kernel::LlFill,
        Kernel::LlRemap,
        Kernel::LlReduceX,
        Kernel::LlReduceY,
        Kernel::LlExpandX,
        Kernel::LlExpandY,
        Kernel::Vignette,
        Kernel::Grain,
        Kernel::ColourGrade,
        Kernel::LogWheels,
        Kernel::SelectiveColour,
        Kernel::Lut,
        Kernel::PlaneBlur,
        Kernel::PictureAcross,
        Kernel::PictureDown,
        Kernel::EdgeRamp,
        Kernel::PlaneSum,
        Kernel::SharpenAdd,
        Kernel::NoiseMean,
        Kernel::NoiseMedian,
        Kernel::NoiseBand,
        Kernel::CellRange,
        Kernel::SpanRange,
        Kernel::IctcpBands,
        Kernel::PlaneMix,
        Kernel::LocalContrast,
        Kernel::Defringe,
        Kernel::MotionBlur,
        Kernel::Qualified,
        Kernel::DerivedChannel,
        Kernel::SmoothApply,
        Kernel::SmoothTransfer,
        Kernel::GlowKnee,
        Kernel::KneeChannel,
        Kernel::QualifierKey,
        Kernel::SignedLuma,
        Kernel::SmoothField,
    ];

    /// Every kernel, as a chain's [`Kernel::bit`]s.
    pub(crate) const EVERY: u128 = u128::MAX >> (128 - Kernel::ALL.len());

    /// Its own bit in a set of kernels.
    pub(crate) fn bit(self) -> u128 {
        1 << self.index()
    }

    /// Its place in [`Kernel::ALL`].
    pub(crate) fn index(self) -> usize {
        Kernel::ALL.iter().position(|k| *k == self).unwrap_or(0)
    }

    /// How it runs. A new pixel kernel is a `fn <name>(i: u32)` on `pixel` in
    /// WGSL and a name in a `Pixel` arm here; the chain picks it up.
    pub(crate) fn way(self) -> Way {
        let own = |reads: &'static [usize], writes: &'static [usize]| {
            Way::Pixel(Touch::Own { reads, writes })
        };
        match self {
            Kernel::SpaceMove
            | Kernel::Primary
            | Kernel::HslBands
            | Kernel::ChannelMatrix
            | Kernel::Levels
            | Kernel::Threshold
            | Kernel::Posterize
            | Kernel::GradientMap
            | Kernel::Cdl
            | Kernel::AddColour
            | Kernel::Fill
            | Kernel::Vibrance
            | Kernel::LumaPrimary
            | Kernel::Curves
            | Kernel::ParametricCurve
            | Kernel::ToneMap
            | Kernel::Expand
            | Kernel::PeakLimit
            | Kernel::MasterHold
            | Kernel::GamutCompress
            | Kernel::PeakBins
            | Kernel::ReachBins
            | Kernel::MasterLook
            | Kernel::ProfileTone
            | Kernel::Vignette
            | Kernel::Grain
            | Kernel::ColourGrade
            | Kernel::LogWheels
            | Kernel::SelectiveColour
            | Kernel::Lut
            | Kernel::GuardClip
            | Kernel::GuardMark
            | Kernel::GuardStep
            | Kernel::GuardBits
            | Kernel::DehazeVeil
            | Kernel::IctcpBands => Way::Pixel(Touch::Nothing),
            // The base plane's offset is word 9; 0, a plane's own start,
            // without one.
            Kernel::Tone => own(&[9], &[]),
            Kernel::DehazeRecover => own(&[1, 2], &[]),
            Kernel::PlaneMix | Kernel::Qualified | Kernel::DerivedChannel => own(&[1], &[]),
            Kernel::LocalContrast | Kernel::SharpenAdd => own(&[1, 2, 3], &[]),
            Kernel::Defringe => own(&[1, 2], &[]),
            Kernel::DehazeDark
            | Kernel::DehazeLuma
            | Kernel::ChannelPlane
            | Kernel::GlowKnee
            | Kernel::QualifierKey
            | Kernel::SignedLuma => own(&[], &[1]),
            Kernel::LlLuma => own(&[], &[4]),
            Kernel::KneeChannel => own(&[2], &[1]),
            Kernel::LlRange | Kernel::MotionBlur | Kernel::SmoothApply | Kernel::SmoothTransfer => {
                Way::Pixel(Touch::Reads)
            }
            Kernel::SmoothField => Way::Pixel(Touch::Writes),
            Kernel::ZeroWords
            | Kernel::LightDark
            | Kernel::LightHist
            | Kernel::LightCut
            | Kernel::LightList
            | Kernel::BoxRuns
            | Kernel::BoxRows
            | Kernel::MinBlocks
            | Kernel::MinOut
            | Kernel::DehazeT
            | Kernel::CellMeans
            | Kernel::CoarseProducts
            | Kernel::CoarseAb
            | Kernel::GuidedUp
            | Kernel::LlFill
            | Kernel::LlRemap
            | Kernel::LlReduceX
            | Kernel::LlReduceY
            | Kernel::LlExpandX
            | Kernel::LlExpandY
            | Kernel::PlaneBlur
            | Kernel::PictureAcross
            | Kernel::PictureDown
            | Kernel::EdgeRamp
            | Kernel::PlaneSum
            | Kernel::NoiseMean
            | Kernel::NoiseMedian
            | Kernel::NoiseBand
            | Kernel::CellRange
            | Kernel::SpanRange => Way::Grid,
        }
    }

    /// The WGSL function's name (a grade spec's name).
    pub(crate) fn name(self) -> &'static str {
        match self {
            Kernel::SpaceMove => spec::SPACE_MOVE.name,
            Kernel::Primary => spec::PRIMARY.name,
            Kernel::Tone => spec::TONE.name,
            Kernel::HslBands => spec::HSL_BANDS.name,
            Kernel::ChannelMatrix => spec::CHANNEL_MATRIX.name,
            Kernel::Levels => spec::LEVELS.name,
            Kernel::Threshold => spec::THRESHOLD.name,
            Kernel::Posterize => spec::POSTERIZE.name,
            Kernel::GradientMap => spec::GRADIENT_MAP.name,
            Kernel::Cdl => spec::CDL.name,
            Kernel::AddColour => spec::ADD_COLOR.name,
            Kernel::Fill => spec::FILL.name,
            Kernel::Vibrance => spec::VIBRANCE.name,
            Kernel::LumaPrimary => spec::LUMA_PRIMARY.name,
            Kernel::Curves => spec::CURVES.name,
            Kernel::ParametricCurve => spec::PARAMETRIC_CURVE.name,
            Kernel::ToneMap => spec::TONE_MAP.name,
            Kernel::Expand => spec::EXPAND.name,
            Kernel::PeakLimit => spec::PEAK_LIMIT.name,
            Kernel::MasterHold => spec::MASTER_HOLD.name,
            Kernel::GamutCompress => spec::GAMUT_COMPRESS.name,
            Kernel::ZeroWords => spec::ZERO_WORDS.name,
            Kernel::PeakBins => spec::PEAK_BINS.name,
            Kernel::ReachBins => spec::REACH_BINS.name,
            Kernel::MasterLook => spec::MASTER_LOOK.name,
            Kernel::ProfileTone => spec::PROFILE_TONE.name,
            Kernel::Vignette => spec::VIGNETTE.name,
            Kernel::Grain => spec::GRAIN.name,
            Kernel::ColourGrade => spec::COLOR_GRADE.name,
            Kernel::LogWheels => spec::LOG_WHEELS.name,
            Kernel::SelectiveColour => spec::SELECTIVE_COLOR.name,
            Kernel::Lut => spec::LUT.name,
            Kernel::GuardClip => "guard_clip",
            Kernel::GuardMark => "guard_mark",
            Kernel::GuardStep => "guard_step",
            Kernel::GuardBits => "guard_bits",
            Kernel::BoxRuns => "box_runs",
            Kernel::BoxRows => "box_rows",
            Kernel::DehazeDark => "dehaze_dark",
            Kernel::MinBlocks => "min_blocks",
            Kernel::MinOut => "min_out",
            Kernel::DehazeT => "dehaze_t",
            Kernel::DehazeLuma => "dehaze_luma",
            Kernel::CellMeans => "cell_means",
            Kernel::CoarseProducts => "coarse_products",
            Kernel::CoarseAb => "coarse_ab",
            Kernel::GuidedUp => "guided_up",
            Kernel::ChannelPlane => "channel_plane",
            Kernel::DehazeRecover => "dehaze_recover",
            Kernel::DehazeVeil => "dehaze_veil",
            Kernel::LightDark => "light_dark",
            Kernel::LightHist => "light_hist",
            Kernel::LightCut => "light_cut",
            Kernel::LightList => "light_list",
            Kernel::LlLuma => "ll_luma",
            Kernel::LlRange => "ll_range",
            Kernel::LlFill => "ll_fill",
            Kernel::LlRemap => "ll_remap",
            Kernel::LlReduceX => "ll_reduce_x",
            Kernel::LlReduceY => "ll_reduce_y",
            Kernel::LlExpandX => "ll_expand_x",
            Kernel::LlExpandY => "ll_expand_y",
            Kernel::PlaneBlur => "plane_blur",
            Kernel::PictureAcross => "picture_across",
            Kernel::PictureDown => "picture_down",
            Kernel::EdgeRamp => "edge_ramp",
            Kernel::PlaneSum => "plane_sum",
            Kernel::SharpenAdd => "sharpen_add",
            Kernel::NoiseMean => "noise_mean",
            Kernel::NoiseMedian => "noise_median",
            Kernel::NoiseBand => "noise_band",
            Kernel::CellRange => "cell_range",
            Kernel::SpanRange => "span_range",
            Kernel::IctcpBands => "ictcp_bands",
            Kernel::PlaneMix => "plane_mix",
            Kernel::LocalContrast => "local_contrast",
            Kernel::Defringe => "defringe",
            Kernel::MotionBlur => "motion_blur",
            Kernel::Qualified => "qualified",
            Kernel::DerivedChannel => "derived_channel",
            Kernel::SmoothApply => "smooth_apply",
            Kernel::SmoothTransfer => "smooth_transfer",
            Kernel::GlowKnee => "glow_knee",
            Kernel::KneeChannel => "knee_channel",
            Kernel::QualifierKey => "qualifier_key",
            Kernel::SignedLuma => "signed_luma",
            Kernel::SmoothField => "smooth_field",
        }
    }
}

/// How a kernel runs (`grade.wgsl`).
#[cfg_attr(not(feature = "gpu"), allow(dead_code))] // read by the device only
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Way {
    /// A function of one pixel, run by the `chain` entry: consecutive ones
    /// are one pass over the picture.
    Pixel(Touch),
    /// An entry point of its own: it reads neighbours, or runs over another
    /// grid than the picture's.
    Grid,
}

/// What a pixel kernel does with the program's scratch (`planes`).
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Touch {
    Nothing,
    /// Reads anywhere in the scratch (another pixel's element, or planes its
    /// words do not name).
    Reads,
    /// Writes likewise.
    Writes,
    /// Only the running pixel's element of each plane it names: the words at
    /// these places hold the planes' offsets.
    Own {
        reads: &'static [usize],
        writes: &'static [usize],
    },
}

/// One plane a chain's record touches: the one at offset `at`, at the running
/// pixel only, or (`None`) anywhere in the scratch.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Span {
    pub at: Option<u32>,
    pub write: bool,
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
impl Span {
    /// Whether two records of one pass over `pixels` may not both have these:
    /// one writes, and another pixel's thread may meet the same word. Planes
    /// at one offset meet only in one thread, which runs its records in order;
    /// planes `pixels` or more apart never meet.
    pub(crate) fn clashes(self, other: Span, pixels: u32) -> bool {
        (self.write || other.write)
            && match (self.at, other.at) {
                (Some(a), Some(b)) => a != b && a.abs_diff(b) < pixels,
                (Some(_), None) | (None, Some(_)) | (None, None) => true,
            }
    }
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
impl Touch {
    /// The planes a record with these words touches.
    pub(crate) fn spans(self, words: &[u32]) -> Vec<Span> {
        let anywhere = |write| vec![Span { at: None, write }];
        match self {
            Touch::Nothing => Vec::new(),
            Touch::Reads => anywhere(false),
            Touch::Writes => anywhere(true),
            Touch::Own { reads, writes } => [(reads, false), (writes, true)]
                .into_iter()
                .flat_map(|(at, write)| {
                    at.iter().map(move |&w| Span {
                        at: words.get(w).copied(),
                        write,
                    })
                })
                .collect(),
        }
    }
}

/// One dispatch: its kernel and the words it reads (`words[0]` the thread
/// count, floats as their bits). The dispatch is sized by `words[0]`, so a
/// step over a coarse level or a cell grid states its own count.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))] // read by the device only
pub(crate) struct Step {
    pub kernel: Kernel,
    pub words: Vec<u32>,
}

/// A grade's dispatches as the device runs them (Pass 118b's and 116e2's
/// shared part): the steps, the pauses where the CPU reads something back
/// before it can plan what follows, and the scratch the steps use.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))] // read by the device only
pub(crate) struct Program {
    pub steps: Vec<Step>,
    /// In order of `before`.
    pub reads: Vec<Read>,
    /// The counts that only word the report: read when the render reads
    /// anything back, never on their own.
    pub tallies: Vec<Tally>,
    /// The scratch every step and every [`Read::then`] uses, in 4-byte
    /// elements: `planes` (f32, binding 6) and `words` (u32, binding 7).
    /// Nothing in them is zeroed: a kernel that needs zeros writes them.
    pub planes: u64,
    pub words: u64,
    /// Counter words the program needs; at least [`COUNTER_WORDS`].
    pub counters: u64,
}

impl Program {
    /// Steps with no pause and no scratch.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))] // the device's test hooks and the tests
    pub(crate) fn steps(steps: Vec<Step>) -> Program {
        Program {
            steps,
            reads: Vec::new(),
            tallies: Vec::new(),
            planes: 0,
            words: 0,
            counters: COUNTER_WORDS,
        }
    }

    /// The bar its output is held to: ICtCp's chain of transcendentals, a sum
    /// over neighbours, or a pixel at a time.
    pub(crate) fn parity(&self) -> ParityClass {
        let runs = |hit: fn(&Kernel) -> bool| self.steps.iter().any(|s| hit(&s.kernel));
        if runs(|k| *k == Kernel::IctcpBands) {
            ParityClass::Transcendental
        } else if !self.reads.is_empty() || runs(|k| k.way() == Way::Grid) {
            ParityClass::Spatial
        } else {
            ParityClass::Pointwise
        }
    }

    /// The steps cut at each pause: `runs[i]` goes before `reads[i]`, the
    /// last run after the last read (`runs.len() == reads.len() + 1`).
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))]
    pub(crate) fn into_runs(self) -> Result<(Vec<Vec<Step>>, Vec<Read>), PixlError> {
        let total = self.steps.len();
        let mut runs = Vec::with_capacity(self.reads.len() + 1);
        let mut steps = self.steps.into_iter();
        let mut at = 0;
        for read in &self.reads {
            if read.before < at || read.before > total {
                return Err(PixlError::Invariant {
                    stage: "grade (gpu)".to_string(),
                    detail: format!(
                        "a read before step {} of {total}, after one before step {at}",
                        read.before
                    ),
                });
            }
            runs.push(steps.by_ref().take(read.before - at).collect::<Vec<_>>());
            at = read.before;
        }
        runs.push(steps.collect());
        Ok((runs, self.reads))
    }
}

/// Which buffer a [`Read`] reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(dead_code)] // Working, Planes and Words: 116e2's reads
pub(crate) enum Scratchpad {
    /// The f32 RGB working buffer over the rectangle (binding 1).
    Working,
    /// The f32 scratch (binding 6).
    Planes,
    /// The u32 scratch (binding 7).
    Words,
    /// The counters (binding 4): words 3..=10 are a kernel's own atomics.
    Counters,
}

/// What a [`Read`] makes of what it read.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))] // read by the device only
pub(crate) enum Then {
    /// The steps that go in at the read's place, and the line of the op it
    /// was read for, when only the reading can say it (Dehaze's light).
    Steps {
        steps: Vec<Step>,
        line: Option<String>,
    },
    /// What was read could not say it: another read at the same place, as a
    /// [`Read`]'s fields.
    Again {
        from: Scratchpad,
        at: u64,
        len: u64,
        then: ThenFn,
    },
}

/// A [`Read`]'s continuation.
pub(crate) type ThenFn = Box<dyn FnOnce(&[u32]) -> Result<Then, PixlError> + Send>;

/// A pause in a render: before `steps[before]`, submit what is queued,
/// wait, read `len` elements of `from` from element `at` (as `u32`;
/// `f32::from_bits` for floats), and run the steps `then` makes of them
/// there, exactly before `steps[before]`, or read again there
/// ([`Then::Again`]). The steps don't pause and fit the program's scratch;
/// their line, if any, replaces the report's line at `op`
/// (`layers[l].stages[s].ops[o]`).
#[cfg_attr(not(feature = "gpu"), allow(dead_code))] // read by the device only
pub(crate) struct Read {
    pub before: usize,
    pub from: Scratchpad,
    pub at: u64,
    pub len: u64,
    pub op: Option<(usize, usize, usize)>,
    pub then: ThenFn,
}

/// A count for a report line: `len` counter words from `at`, and the line
/// they make of the report's `op` (`layers[l].stages[s].ops[o]`).
#[cfg_attr(not(feature = "gpu"), allow(dead_code))] // read by the device only
pub(crate) struct Tally {
    pub at: u64,
    pub len: u64,
    pub op: (usize, usize, usize),
    #[allow(clippy::type_complexity)]
    pub line: Box<dyn FnOnce(&[u32]) -> String + Send>,
}

/// A program recorded, its counts still on the device: `len` words of
/// `counters` from word `at` hold them once its work has run.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) struct Graded {
    pub report: crate::color::grade::GradeReport,
    pub tallies: Vec<Tally>,
    pub counters: Arc<GpuBuffer>,
    pub at: u64,
    pub len: u64,
}

impl Graded {
    /// The report once its counts (`words`) are read.
    pub(crate) fn settle(self, words: &[u32]) -> crate::color::grade::GradeReport {
        let mut report = self.report;
        for t in self.tallies {
            let own = words
                .iter()
                .skip(t.at as usize)
                .take(t.len as usize)
                .copied()
                .collect::<Vec<u32>>();
            reword(&mut report, t.op, (t.line)(&own));
        }
        report
    }
}

/// A report's lines, its ops' in order.
pub(crate) fn lines(report: &crate::color::grade::GradeReport) -> Vec<String> {
    report
        .layers
        .iter()
        .flat_map(|l| &l.stages)
        .flat_map(|s| s.ops.iter().cloned())
        .collect()
}

/// A report's line at `op` replaced.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) fn reword(
    report: &mut crate::color::grade::GradeReport,
    (l, s, o): (usize, usize, usize),
    line: String,
) {
    if let Some(slot) = report
        .layers
        .get_mut(l)
        .and_then(|x| x.stages.get_mut(s))
        .and_then(|x| x.ops.get_mut(o))
    {
        *slot = line;
    }
}

/// The first counter word a kernel may use for its own atomics; the
/// counters run to [`COUNTER_WORDS`]. A render zeroes them all first.
pub(crate) const SPARE_COUNTERS: u64 = 3;
/// The minimum counter words: the check's, the guard's pulls (two), the
/// local Laplacian's two, and six spare for counted ops. A program may state
/// more in its [`Program::counters`].
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) const COUNTER_WORDS: u64 = 11;

/// Threads per workgroup, as the kernels declare.
pub(crate) const WORKGROUP: u32 = 256;

/// `common.wgsl`'s `prefix_stretch` over what a group's threads hold, step
/// for step, for the tests that run its callers.
#[cfg(test)]
pub(crate) fn prefix_stretch<T: Copy>(stretch: &mut [T; 256], add: impl Fn(T, T) -> T) {
    for j in 0..16 {
        for k in 16 * j + 1..16 * j + 16 {
            stretch[k] = add(stretch[k - 1], stretch[k]);
        }
    }
    for k in (31..256).step_by(16) {
        stretch[k] = add(stretch[k - 16], stretch[k]);
    }
    for j in (16..256).filter(|j| j % 16 != 15) {
        stretch[j] = add(stretch[(j & 0xf0) - 1], stretch[j]);
    }
}

/// The sides of a workgroup's pixels where a kernel reads its source in any
/// direction: near pixels read near texels, which rows of 256 do not (a turned
/// Lanczos takes a third of the time on an RTX 5060, half on an M2 Pro).
pub(crate) const SQUARE: [u32; 2] = [16, 16];
/// And where it reads down columns: half the time of rows on the RTX 5060
/// past a hundred taps, the same on the M2 Pro.
pub(crate) const UPRIGHT: [u32; 2] = [32, 8];

/// The threads of a dispatch over `width` × `height` pixels in blocks of
/// `sides`, a workgroup each (`block_pixel` gives a thread its pixel; those
/// past the picture have none). Refused by `field` past what a dispatch counts.
pub(crate) fn blocked(
    [width, height]: [u32; 2],
    sides: [u32; 2],
    field: &str,
) -> Result<u32, PixlError> {
    width
        .div_ceil(sides[0])
        .checked_mul(height.div_ceil(sides[1]))
        .and_then(|blocks| blocks.checked_mul(WORKGROUP))
        .ok_or_else(|| PixlError::invalid(field, "more pixels than a GPU dispatch counts"))
}

/// The workgroups a dispatch of `threads` threads takes, 256 to a group,
/// as `[x, y]` with `x ≤ max_groups` (the kernels fold `y` back with
/// `pixel_index`); `None` past what the device dispatches.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) fn grid(threads: u32, max_groups: u32) -> Option<[u32; 2]> {
    let groups = threads.div_ceil(WORKGROUP);
    let y = groups.div_ceil(max_groups.max(1));
    (y <= max_groups).then_some([groups.min(max_groups), y])
}

/// The grade, planned for the frame as the CPU plans it, as the device's
/// program over `window`, with its report lines; the master's guard runs
/// with it when the plan carries one (116d). Refused by field path, before
/// anything is dispatched, for what this release has no kernel for: a
/// layer's mask, opacity or blend, an HDR or Little CMS stage space, any
/// op's smoothing, Tone's guided base, and any op but `Primary`, `Tone`
/// (no base, or a local-Laplacian one: 118b), `HslBands` and `Dehaze`
/// (116e). A layer that is off, and an op at its identity, dispatch
/// nothing, as on the CPU (item 15).
#[cfg(test)]
pub(crate) fn plan_grade(
    plan: &crate::color::grade_run::GradePlan,
    window: &crate::framing::Window,
) -> Result<(Program, crate::color::grade::GradeReport), PixlError> {
    plan_grade_as(plan, window, GuardSums::DoubleSingle)
}

/// How the guard's kernels decide whether a pixel is a colour (Pass 116d).
/// The pull is f32 either way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
pub enum GuardSums {
    /// Double-single (an f32 pair, about 48 bits): the CPU's f64 decision
    /// but within about 1e-14 of the tolerance line. What a render uses.
    DoubleSingle,
    /// Plain f32: for counting the decisions f32 alone would flip.
    #[cfg(test)]
    F32,
}

/// The guard's words: `[pixels, double-single, edges, inner edges, 0]`,
/// then `to_xyz` and `to_rec2020` in double-single (row-major, hi then lo),
/// `from_xyz` and white's `(X/Y, Z/Y)` in f32, the inner lines and the
/// edges' lines in double-single (`e_x, e_y, c`), and for the pull each
/// edge in `(X/Y, Z/Y)` as its start less white and its direction, f32 from
/// f64 (`a − w`, `b − a`: the shader subtracts no two close vertices, which
/// lost ~1e-3 of a short edge's direction in f32). The 0 is a word the shader compiler can't see,
/// which keeps it from simplifying the double-single sums away.
fn guard_words(guard: &crate::color::pixlrgb::Guard, pixels: u32, sums: GuardSums) -> Vec<u32> {
    let t = guard.device_tables();
    let split = |v: f64| {
        let hi = v as f32;
        [hi.to_bits(), ((v - f64::from(hi)) as f32).to_bits()]
    };
    let mut w = vec![
        pixels,
        u32::from(sums == GuardSums::DoubleSingle),
        t.edges.len() as u32,
        t.inner.len() as u32,
        0,
    ];
    for m in [&t.to_xyz, &t.to_rec2020] {
        w.extend(m.iter().flatten().flat_map(|&v| split(v)));
    }
    w.extend(t.from_xyz.iter().flatten().map(|&v| (v as f32).to_bits()));
    w.extend(t.white_ac.iter().map(|&v| (v as f32).to_bits()));
    for line in t.inner.iter().chain(&t.edges) {
        w.extend(line.iter().flat_map(|&v| split(v)));
    }
    let n = t.range_ac.len();
    for i in 0..n {
        let (a, b) = (t.range_ac[i], t.range_ac[(i + 1) % n]);
        let edge = [
            a[0] - t.white_ac[0],
            a[1] - t.white_ac[1],
            b[0] - a[0],
            b[1] - a[1],
        ];
        w.extend(edge.iter().map(|&v| (v as f32).to_bits()));
    }
    w
}

/// [`plan_grade`], with the guard's sums named.
#[cfg(test)]
pub(crate) fn plan_grade_as(
    plan: &crate::color::grade_run::GradePlan,
    window: &crate::framing::Window,
    sums: GuardSums,
) -> Result<(Program, crate::color::grade::GradeReport), PixlError> {
    plan_grade_held(plan, window, sums, &HeldCtx::off())
}

/// What a GPU grade holds or measures (Pass 116e): the request's held
/// measurements, where a measurement made on a readback is kept (by the
/// read's continuation, so shared), and the CPU threads that measure.
pub(crate) struct HeldCtx<'a> {
    pub given: Option<&'a crate::held::HeldMeasurements>,
    pub made: Arc<std::sync::Mutex<Vec<crate::held::HeldEntry>>>,
    pub threads: usize,
    /// The caller's render cache and a digest of the picture and grade
    /// ([`spatial::estimates`]), where a device's noise estimate is kept.
    pub estimates: Option<(&'a crate::graph::RenderCache, [u8; 32])>,
}

impl HeldCtx<'_> {
    /// Nothing held; what is measured is kept nowhere.
    #[cfg_attr(not(feature = "gpu"), allow(dead_code))] // the device's test hooks and the tests
    pub(crate) fn off() -> HeldCtx<'static> {
        HeldCtx {
            given: None,
            made: Arc::new(std::sync::Mutex::new(Vec::new())),
            threads: 1,
            estimates: None,
        }
    }
}

/// A grade step's words: the pixel count, then a spec's packed fields.
fn with_count(pixels: u32, fields: spec::Pack) -> Result<Vec<u32>, PixlError> {
    let mut w = vec![pixels];
    w.extend(fields.done()?);
    Ok(w)
}

/// A spline's words as `spline` in grade.wgsl reads them: its point count
/// (as bits), then its xs, ys and tangents.
fn spline_words(s: &crate::color::grade_run::Spline) -> Result<Vec<f32>, PixlError> {
    let n = u32::try_from(s.xs.len()).map_err(|_| {
        PixlError::invalid("grade", "a curve with more points than a GPU word counts")
    })?;
    Ok([
        vec![f32::from_bits(n)],
        s.xs.clone(),
        s.ys.clone(),
        s.ms.clone(),
    ]
    .concat())
}

/// Tone's words, on the pixel's own luma or (Pass 118b) a base plane at
/// `base` in the scratch.
fn tone_words(
    pixels: u32,
    t: &crate::color::grade::Tone,
    luma: [f32; 3],
    base: Option<u32>,
) -> Result<Vec<u32>, PixlError> {
    with_count(
        pixels,
        spec::TONE
            .pack()
            .v3("luma", luma)
            .f("highlights", t.highlights)
            .f("shadows", t.shadows)
            .f("whites", t.whites)
            .f("blacks", t.blacks)
            .u("base_on", u32::from(base.is_some()))
            .u("base", base.unwrap_or(0)),
    )
}

/// `words` hold the `want` a read asked for.
fn read_held(words: &[u32], want: u64, field: &str) -> Result<(), PixlError> {
    match words.len() as u64 == want {
        true => Ok(()),
        false => Err(PixlError::Invariant {
            stage: "grade (gpu)".to_string(),
            detail: format!(
                "{field}: the readback held {} words, {want} were asked for",
                words.len()
            ),
        }),
    }
}

/// A Dehaze's pause: before `before`, the device's list of the pixels its
/// light can be made of ([`dehaze::light`]) read back, the light chosen from
/// them by the CPU's own code, and the op's steps planned from that light; on
/// the whole frame the light is kept in the run's record ([`crate::held`]). A
/// region that measures holds only its part, as on the CPU, and keeps
/// nothing. Where more pixels reach the cut than the list holds (a flat sky),
/// the working buffer (the op's input) is read back instead and measured
/// whole. `kept` takes the light and where it came from, for later renders of
/// the same input ([`plan::Planner::light`]).
#[allow(clippy::too_many_arguments)]
fn dehaze_read(
    d: crate::color::grade::Dehaze,
    light: &dehaze::Light,
    before: usize,
    op: (usize, usize, usize),
    window: &crate::framing::Window,
    luma: [f32; 3],
    field: String,
    held: &HeldCtx<'_>,
    kept: Option<Arc<std::sync::OnceLock<([f32; 3], String)>>>,
) -> Result<Read, PixlError> {
    let window = *window;
    let whole = (window.width, window.height) == (window.frame_width, window.frame_height);
    let (w, h) = (window.width as usize, window.height as usize);
    let picture = (w as u64) * (h as u64) * 3;
    let (take, cap) = (light.take, light.cap);
    let list = (dehaze::LIGHT_HEAD + dehaze::LIGHT_ENTRY * cap) as u64;
    let made = held.made.clone();
    let threads = held.threads;
    let r = dehaze::radius_px(&d, &window);
    let path = field.clone();
    let lit = move |a: [f32; 3], from: String| -> Result<Then, PixlError> {
        let planned = dehaze::plan(&d, a, &from, &window, luma, &path)?;
        if let Some(slot) = kept {
            slot.get_or_init(|| (a, from));
        }
        if whole {
            made.lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(crate::held::HeldEntry {
                    path,
                    frame: (window.frame_width, window.frame_height),
                    value: crate::held::Held::Dehaze {
                        radius_px: r,
                        light: a,
                    },
                });
        }
        Ok(Then::Steps {
            steps: planned.steps,
            line: Some(planned.line),
        })
    };
    let then: ThenFn = Box::new(move |words: &[u32]| {
        read_held(words, list, &field)?;
        let count = words[1] as usize;
        if count > cap {
            return Ok(Then::Again {
                from: Scratchpad::Working,
                at: 0,
                len: picture,
                then: Box::new(move |words: &[u32]| {
                    read_held(words, picture, &field)?;
                    let buf: Vec<f32> = words.iter().map(|&v| f32::from_bits(v)).collect();
                    let (a, taken) = crate::color::detail::dehaze_light(&buf, w, h, r, threads);
                    drop(buf);
                    lit(
                        a,
                        format!(
                            "from the {taken} haziest px, measured on the CPU from the whole picture read back ({count} px reach the cut, past the device's list of {cap})"
                        ),
                    )
                }),
            });
        }
        // The list in pixel order, so an entry's place ranks and sums as its
        // pixel does.
        let mut listed = words[dehaze::LIGHT_HEAD..][..dehaze::LIGHT_ENTRY * count]
            .as_chunks::<{ dehaze::LIGHT_ENTRY }>()
            .0
            .to_vec();
        listed.sort_unstable_by_key(|e| e[0]);
        let keys = listed.iter().enumerate().map(|(i, e)| (e[1], i)).collect();
        let (a, taken) = crate::color::detail::haziest_mean(keys, take, |i| {
            let [_, _, r, g, b] = listed[i];
            [r, g, b].map(f32::from_bits)
        });
        lit(
            a,
            format!(
                "from the {taken} haziest px, measured on the CPU from the {count} the device listed ({} KiB read back)",
                (list * 4).div_ceil(1024)
            ),
        )
    });
    Ok(Read {
        before,
        from: Scratchpad::Words,
        at: 0,
        len: list,
        op: Some(op),
        then,
    })
}

/// A sample of a [`GpuFrame`]'s upload, little-endian as `Encode::Pixels`
/// writes it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum GpuSample {
    /// 16-bit half floats.
    F16,
    /// 32-bit floats.
    F32,
}

impl GpuSample {
    fn bytes(self) -> usize {
        match self {
            GpuSample::F16 => 2,
            GpuSample::F32 => 4,
        }
    }
}

/// The shape of a [`GpuFrame`] (Pass 116b).
///
/// **What a frame is:** the grade's input, the working buffer as the CPU's
/// float pass hands it to the grade: linear PixlRGB, D65, unclipped (above
/// 1.0 and below 0 as the ingest left it), after the ingest, the lens, the
/// retouch and the master's look, and before the region's cut, framing, the
/// resample, output sharpening, overlays and the egress. Its size is the
/// oriented frame's, the one a mask's normalised geometry is a fraction of
/// (item 17). A GPU grade of a frame is held to the CPU's grade of the same
/// pixels by the parity bar; a frame made smaller than the source before
/// upload is not what a CPU render with `resize` does (the CPU resamples
/// after the grade), so spatial ops will differ from such an export.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GpuFrameSpec {
    /// Refused by `gpu_frame.width` at 0.
    pub width: u32,
    /// Refused by `gpu_frame.height` at 0.
    pub height: u32,
    /// The type of each sample uploaded.
    pub sample: GpuSample,
    /// Interleaved RGBA when set, RGB otherwise. Alpha is carried to the
    /// readback untouched (item 7: alpha never enters the colour engine).
    pub alpha: bool,
}

impl GpuFrameSpec {
    pub(crate) fn channels(&self) -> usize {
        if self.alpha { 4 } else { 3 }
    }

    /// The upload's length in bytes, or `None` past `usize`.
    pub(crate) fn byte_len(&self) -> Option<usize> {
        (self.width as usize)
            .checked_mul(self.height as usize)?
            .checked_mul(self.channels())?
            .checked_mul(self.sample.bytes())
    }
}

/// The grade's input, uploaded once to a [`GpuSession`]'s device and read by
/// every render that names it (`Resources::gpu_frames`, read by `GpuFrameRead`)
/// until the caller drops it (Pass 116b). Owned by the
/// caller: PIXL keeps nothing between calls but what the caller holds. See
/// [`GpuFrameSpec`] for what the pixels must be.
pub struct GpuFrame {
    pub(crate) session: Arc<GpuSession>,
    pub(crate) spec: GpuFrameSpec,
    pub(crate) upload_ms: f64,
    /// Pixels from one line of the buffer to the next: the width, or more in a
    /// frame copied from a texture.
    pub(crate) row: u32,
    #[cfg(feature = "gpu")]
    pub(crate) buffer: wgpu::Buffer,
}

impl GpuFrame {
    /// Check `pixels` against `spec` and upload them to `session`'s device.
    /// Refused, before anything is allocated on the device:
    /// - by `gpu_frame.width` / `gpu_frame.height` at 0, and by `gpu_frame`
    ///   past the device's largest buffer;
    /// - by `pixels` for a length that isn't `width · height · channels ·
    ///   bytes`, and, naming the first sample, for a NaN or an infinity or an
    ///   alpha outside `0..=1` (a frame is never cleaned up for the caller);
    /// - as a render is, on a session whose device has failed.
    ///
    /// `NotImplemented` without the `gpu` feature.
    pub fn upload(
        session: Arc<GpuSession>,
        spec: GpuFrameSpec,
        pixels: &[u8],
    ) -> Result<Arc<GpuFrame>, PixlError> {
        let started = Instant::now();
        check_frame(&spec, pixels)?;
        upload_frame(session, spec, pixels, started)
    }

    /// The frame's width in pixels.
    pub fn width(&self) -> u32 {
        self.spec.width
    }

    /// The frame's height in pixels.
    pub fn height(&self) -> u32 {
        self.spec.height
    }

    /// The shape the frame was uploaded with.
    pub fn spec(&self) -> GpuFrameSpec {
        self.spec
    }

    /// The session the frame lives on: a render that reads it runs on
    /// this session.
    pub fn session(&self) -> &Arc<GpuSession> {
        &self.session
    }

    /// How long [`GpuFrame::upload`] took, the checks included, or the copy
    /// out of a [`GpuTexture`].
    pub fn upload_ms(&self) -> f64 {
        self.upload_ms
    }

    /// The uploaded bytes, back from the device: the Mac's test that an
    /// upload is bit-exact.
    #[cfg(feature = "gpu")]
    #[doc(hidden)]
    pub fn read_back(&self) -> Result<Vec<u8>, PixlError> {
        device::read_frame(self)
    }
}

/// The checks before upload: the shape, then every sample a number and every
/// alpha in `0..=1`.
pub(crate) fn check_frame(spec: &GpuFrameSpec, pixels: &[u8]) -> Result<(), PixlError> {
    if spec.width == 0 {
        return Err(PixlError::invalid(
            "gpu_frame.width",
            "a frame has at least one column",
        ));
    }
    if spec.height == 0 {
        return Err(PixlError::invalid(
            "gpu_frame.height",
            "a frame has at least one row",
        ));
    }
    if spec.byte_len() != Some(pixels.len()) {
        return Err(PixlError::invalid(
            "pixels",
            format!(
                "a {}x{} {} {:?} frame needs {} bytes, the buffer holds {}",
                spec.width,
                spec.height,
                if spec.alpha { "RGBA" } else { "RGB" },
                spec.sample,
                spec.byte_len()
                    .map_or("more than usize".to_string(), |n| n.to_string()),
                pixels.len()
            ),
        ));
    }
    let ch = spec.channels();
    let bytes = spec.sample.bytes();
    let value = |c: &[u8]| match spec.sample {
        GpuSample::F16 => f32::from(half::f16::from_le_bytes([c[0], c[1]])),
        GpuSample::F32 => f32::from_le_bytes([c[0], c[1], c[2], c[3]]),
    };
    // Every sample at once first, with no branch a sample (the alphas apart):
    // only a frame that fails is searched for the sample to name.
    let numbers = match spec.sample {
        GpuSample::F16 => pixels.as_chunks::<2>().0.iter().fold(true, |all, c| {
            all & half::f16::from_le_bytes([c[0], c[1]]).is_finite()
        }),
        GpuSample::F32 => pixels.as_chunks::<4>().0.iter().fold(true, |all, c| {
            all & f32::from_le_bytes([c[0], c[1], c[2], c[3]]).is_finite()
        }),
    };
    let alphas = !spec.alpha
        || pixels.chunks_exact(ch * bytes).fold(true, |all, px| {
            all & (0.0..=1.0).contains(&value(&px[3 * bytes..]))
        });
    if numbers && alphas {
        return Ok(());
    }
    for (i, c) in pixels.chunks_exact(bytes).enumerate() {
        let v = value(c);
        let alpha = spec.alpha && i % ch == 3;
        if !v.is_finite() || (alpha && !(0.0..=1.0).contains(&v)) {
            return Err(PixlError::invalid(
                "pixels",
                format!(
                    "sample {i} (pixel {}, channel {}) is {v}: {}",
                    i / ch,
                    i % ch,
                    if v.is_finite() {
                        "an alpha outside 0..=1"
                    } else {
                        "a frame's every sample is a number"
                    }
                ),
            ));
        }
    }
    Ok(())
}

#[cfg(feature = "gpu")]
fn upload_frame(
    session: Arc<GpuSession>,
    spec: GpuFrameSpec,
    pixels: &[u8],
    started: Instant,
) -> Result<Arc<GpuFrame>, PixlError> {
    let buffer = device::upload_frame(&session, pixels)?;
    Ok(Arc::new(GpuFrame {
        session,
        spec,
        upload_ms: started.elapsed().as_secs_f64() * 1e3,
        row: spec.width,
        buffer,
    }))
}

#[cfg(not(feature = "gpu"))]
fn upload_frame(
    _session: Arc<GpuSession>,
    _spec: GpuFrameSpec,
    _pixels: &[u8],
    _started: Instant,
) -> Result<Arc<GpuFrame>, PixlError> {
    Err(PixlError::NotImplemented {
        feature: "GpuFrame (this build lacks the `gpu` feature)".into(),
    })
}

/// A dropped frame's buffer is freed: the WebGPU mirror lets go of its own.
#[cfg(feature = "gpu")]
impl Drop for GpuFrame {
    fn drop(&mut self) {
        self.session.dev.forget(&self.buffer);
    }
}

/// Two frames are equal only when they are the same frame.
impl PartialEq for GpuFrame {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self, other)
    }
}

impl Eq for GpuFrame {}

impl fmt::Debug for GpuFrame {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("GpuFrame")
            .field("spec", &self.spec)
            .field("session", &self.session.adapter)
            .finish_non_exhaustive()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::grade::{
        AdjustmentSmoothing, BandAdjust, Blend, Grade, GradeLayer, GradeOp, GradeSpace, GradeStage,
        HslBands, LocalLaplacianBase, Primary, Rgb, Tone, ToneBase,
    };
    use crate::color::grade_run;
    use crate::color::{ColourSpaceRef, RenderingIntent};

    fn grade(enabled: bool, opacity: f32, stages: Vec<GradeStage>) -> Grade {
        Grade {
            layers: vec![GradeLayer {
                name: "look".into(),
                enabled,
                opacity,
                mask: None,
                blend: Blend::NORMAL,
                stages,
            }],
        }
    }

    fn p3(ops: Vec<GradeOp>) -> GradeStage {
        GradeStage {
            space: GradeSpace::Encoded {
                space: ColourSpaceRef::DisplayP3,
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            },
            ops,
        }
    }

    fn linear(ops: Vec<GradeOp>) -> GradeStage {
        GradeStage {
            space: GradeSpace::LinearWorking,
            ops,
        }
    }

    fn tone(base: Option<ToneBase>, smoothing: Option<AdjustmentSmoothing>) -> GradeOp {
        GradeOp::Tone(Tone {
            highlights: -0.5,
            shadows: 0.4,
            whites: 0.0,
            blacks: 0.0,
            smoothing,
            base,
        })
    }

    fn exposure() -> GradeOp {
        GradeOp::Primary(Primary {
            exposure: 0.3,
            ..Primary::IDENTITY
        })
    }

    fn bands() -> GradeOp {
        let mut b = HslBands {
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
        b.blue.luminance = -0.6;
        GradeOp::HslBands(b)
    }

    fn planned(g: &Grade) -> Result<(Vec<Step>, crate::color::grade::GradeReport), PixlError> {
        let plan = grade_run::plan(g, false, None, 4, 4, crate::limits::Cap::NONE)?;
        plan_grade(&plan, &crate::framing::Window::full(4, 4)).map(|(p, r)| (p.steps, r))
    }

    fn kernels(g: &Grade) -> Vec<Kernel> {
        planned(g).unwrap().0.iter().map(|s| s.kernel).collect()
    }

    /// Records share a pass unless one writes what another pixel's thread may
    /// meet: planes of `n` at one offset, or `n` or more apart, never do.
    #[test]
    fn records_clash_only_where_two_pixels_may_meet_a_written_word() {
        let n = 100u32;
        let read = |at| Span { at, write: false };
        let write = |at| Span { at, write: true };
        for (a, b, clash) in [
            (read(Some(0)), read(Some(50)), false),
            (read(None), read(None), false),
            (write(Some(0)), write(Some(100)), false),
            (write(Some(200)), read(Some(200)), false),
            (write(Some(0)), read(Some(99)), true),
            (write(Some(150)), write(Some(100)), true),
            (write(None), read(Some(0)), true),
            (read(None), write(Some(0)), true),
        ] {
            assert_eq!(a.clashes(b, n), clash, "{a:?} {b:?}");
            assert_eq!(b.clashes(a, n), clash, "{b:?} {a:?}");
        }
        // The planes a record's words name, and no others.
        let spans = |k: Kernel, words: &[u32]| match k.way() {
            Way::Pixel(touch) => touch.spans(words),
            Way::Grid => panic!("{k:?} is no pixel kernel"),
        };
        assert_eq!(spans(Kernel::DehazeLuma, &[n, 300]), [write(Some(300))]);
        assert_eq!(
            spans(Kernel::KneeChannel, &[n, 100, 200, 2]),
            [read(Some(200)), write(Some(100))]
        );
        assert!(spans(Kernel::Primary, &[n]).is_empty());
        assert_eq!(spans(Kernel::MotionBlur, &[n, 0]), [read(None)]);
    }

    fn refused(g: &Grade) -> String {
        match planned(g) {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            Err(e) => panic!("refused, but not by field: {e}"),
            Ok(_) => panic!("planned"),
        }
    }

    #[test]
    fn a_grade_plans_as_its_kernels_and_an_identity_dispatches_nothing() {
        let g = grade(
            true,
            1.0,
            vec![p3(vec![
                exposure(),
                GradeOp::Primary(Primary::IDENTITY),
                tone(None, None),
                bands(),
            ])],
        );
        assert_eq!(
            kernels(&g),
            [
                Kernel::SpaceMove,
                Kernel::Primary,
                Kernel::Tone,
                Kernel::HslBands,
                Kernel::SpaceMove
            ]
        );
        let (steps, report) = planned(&g).unwrap();
        assert!(
            steps.iter().all(|s| s.words[0] == 16),
            "every step reads the pixel count first"
        );
        assert_eq!(report.layers[0].stages[0].ops.len(), 4);
        assert!(report.layers[0].applied);
        // The working space needs no move.
        assert_eq!(
            kernels(&grade(true, 1.0, vec![linear(vec![exposure()])])),
            [Kernel::Primary]
        );
        // A layer that is off dispatches nothing, and says so.
        let (steps, report) = planned(&grade(false, 1.0, vec![linear(vec![exposure()])])).unwrap();
        assert!(steps.is_empty() && !report.layers[0].applied);
    }

    /// What one program does not run is refused by its field, never run on the
    /// CPU behind the device's back.
    #[test]
    fn what_a_program_does_not_run_is_refused_by_its_field() {
        let profile = GradeStage {
            space: GradeSpace::Encoded {
                space: ColourSpaceRef::Icc(
                    include_bytes!("../../docs/pixlrgb/PixlRGB.icc").to_vec(),
                ),
                intent: RenderingIntent::RelativeColorimetric,
                black_point_compensation: false,
            },
            ops: vec![exposure()],
        };
        for (field, g) in [
            ("stages[0].space", grade(true, 1.0, vec![profile])),
            ("opacity", grade(true, 0.5, vec![linear(vec![exposure()])])),
        ] {
            assert_eq!(refused(&g), format!("grade.layers[0].{field}"));
        }
    }

    /// 0.21.0 (wp08)'s LumaPrimary, GainBalance and the hue → luma and
    /// sat → sat curves plan as their kernels (wave 2).
    #[test]
    fn the_0_21_curve_ops_plan_as_their_kernels() {
        use crate::color::grade::{Curve, CurvePoint, Curves, GainBalance, LumaPrimary};
        let curve = |y0: f32, y1: f32| Curve {
            points: vec![CurvePoint { x: 0.0, y: y0 }, CurvePoint { x: 1.0, y: y1 }],
        };
        let curves = |hue_vs_luma: Option<Curve>, saturation_vs_saturation: Option<Curve>| {
            GradeOp::Curves(Curves {
                master: None,
                red: None,
                green: None,
                blue: None,
                luma_vs_saturation: None,
                hue_vs_saturation: None,
                hue_vs_hue: None,
                hue_vs_luma,
                saturation_vs_saturation,
                refine_saturation: None,
            })
        };
        let ops = [
            (
                GradeOp::LumaPrimary(LumaPrimary {
                    lift: 0.02,
                    gamma: 1.1,
                    gain: 1.05,
                    mix: 0.7,
                }),
                Kernel::LumaPrimary,
            ),
            (
                GradeOp::GainBalance(GainBalance {
                    temperature_kelvin: 5000.0,
                    tint: 0.0,
                    hold_luminance: true,
                }),
                Kernel::ChannelMatrix,
            ),
            (curves(Some(curve(0.5, 0.5)), None), Kernel::Curves),
            (curves(None, Some(curve(1.0, 0.6))), Kernel::Curves),
        ];
        for (op, kernel) in ops {
            for stage in [
                p3(vec![exposure(), op.clone()]),
                linear(vec![exposure(), op.clone()]),
            ] {
                let k = kernels(&grade(true, 1.0, vec![stage]));
                assert!(k.contains(&kernel), "{op:?}: {k:?}");
            }
        }
    }

    /// The Photoshop ops plan as their kernels; an identity among them
    /// dispatches nothing, as on the CPU.
    #[test]
    fn the_photoshop_ops_plan_as_their_kernels() {
        use crate::color::grade::{
            ColourFamily, GradientMap, GradientStop, Levels, MotionBlur, Posterize,
            SelectiveAdjustment, SelectiveColour, Threshold,
        };
        let adj = |cyan: f32| SelectiveAdjustment {
            colour: ColourFamily::Reds,
            cyan,
            magenta: 0.0,
            yellow: 0.0,
            black: 0.0,
        };
        for (op, kernel) in [
            (
                GradeOp::Levels(Levels {
                    black: 0.1,
                    white: 0.9,
                    gamma: 1.5,
                }),
                Kernel::Levels,
            ),
            (
                GradeOp::Threshold(Threshold { level: 0.5 }),
                Kernel::Threshold,
            ),
            (
                GradeOp::Posterize(Posterize { levels: 4 }),
                Kernel::Posterize,
            ),
            (
                GradeOp::GradientMap(GradientMap {
                    stops: vec![
                        GradientStop {
                            position: 0.0,
                            colour: Rgb::ZERO,
                        },
                        GradientStop {
                            position: 1.0,
                            colour: Rgb::ONE,
                        },
                    ],
                }),
                Kernel::GradientMap,
            ),
        ] {
            assert_eq!(
                kernels(&grade(
                    true,
                    1.0,
                    vec![linear(vec![exposure(), op.clone()])]
                )),
                [Kernel::Primary, kernel],
                "{op:?}"
            );
        }
        assert_eq!(
            kernels(&grade(
                true,
                1.0,
                vec![p3(vec![
                    exposure(),
                    GradeOp::SelectiveColour(SelectiveColour {
                        adjustments: vec![adj(0.5)],
                        relative: false,
                    }),
                ])]
            )),
            [
                Kernel::SpaceMove,
                Kernel::Primary,
                Kernel::SelectiveColour,
                Kernel::SpaceMove,
            ],
            "selective colour"
        );
        for op in [
            GradeOp::Levels(Levels {
                black: 0.0,
                white: 1.0,
                gamma: 1.0,
            }),
            GradeOp::MotionBlur(MotionBlur {
                distance: 0.0,
                angle_degrees: 20.0,
            }),
            GradeOp::SelectiveColour(SelectiveColour {
                adjustments: vec![adj(0.0)],
                relative: false,
            }),
        ] {
            // Planned, and dispatching nothing but the exposure before it.
            assert_eq!(
                kernels(&grade(
                    true,
                    1.0,
                    vec![linear(vec![exposure(), op.clone()])]
                )),
                [Kernel::Primary],
                "{op:?}"
            );
        }
    }

    fn dehaze_op(amount: f32) -> GradeOp {
        GradeOp::Dehaze(crate::color::grade::Dehaze {
            amount,
            radius: 0.05,
            smoothing: None,
        })
    }

    /// The words a light's read holds (`len` of them) for a device that
    /// listed `listed` (`index`, dark value, colour) and counted `count`.
    fn light_list(len: u64, count: u32, listed: &[(u32, f32, [f32; 3])]) -> Vec<u32> {
        let mut words = vec![0, count];
        for &(i, dark, rgb) in listed {
            words.extend([i, crate::color::detail::order_key(dark)]);
            words.extend(rgb.map(f32::to_bits));
        }
        words.resize(len as usize, 0);
        words
    }

    fn planned_by(then: ThenFn, words: &[u32]) -> (Vec<Step>, String) {
        let Then::Steps { steps, line } = then(words).unwrap() else {
            panic!("the light is measured");
        };
        (steps, line.unwrap_or_default())
    }

    /// A Denoise's estimate is read from tile statistics once and kept in
    /// the caller's cache: a later render of the same picture plans from it,
    /// whatever the strength, and one of another picture or reach reads again.
    #[test]
    fn a_kept_noise_estimate_reads_nothing_back() {
        let cache = crate::graph::RenderCache::new(1 << 20);
        let window = crate::framing::Window::full(64, 48);
        // The read's length, and the words planned once it is answered.
        let planned = |strength: f32, reach: f32, seen: u8| {
            let op = GradeOp::Denoise(crate::color::grade::Denoise {
                luminance: strength,
                luminance_detail: 0.5,
                colour: strength,
                colour_detail: 0.5,
                reach,
            });
            let g = grade(true, 1.0, vec![linear(vec![op])]);
            let plan = grade_run::plan(&g, false, None, 64, 48, crate::limits::Cap::NONE).unwrap();
            let ctx = HeldCtx {
                estimates: Some((&cache, [seen; 32])),
                ..HeldCtx::off()
            };
            let (program, _) =
                plan_grade_held(&plan, &window, GuardSums::DoubleSingle, &ctx).unwrap();
            let median = program
                .steps
                .iter()
                .any(|s| s.kernel == Kernel::NoiseMedian);
            let read = program.reads.into_iter().next().map(|read| {
                assert_eq!(read.from, Scratchpad::Words);
                (read.then)(&vec![0; read.len as usize]).unwrap();
                read.len
            });
            assert_eq!(median, read.is_some());
            read
        };
        // 2 × 2 tiles, a mean and two levels' medians, three planes.
        assert_eq!(planned(0.5, 0.1, 1), Some(4 * 3 * 3));
        assert_eq!(planned(0.5, 0.1, 1), None);
        assert_eq!(planned(0.9, 0.1, 1), None);
        assert!(planned(0.5, 0.1, 2).is_some(), "another picture");
        // One level.
        assert_eq!(planned(0.5, 0.04, 1), Some(4 * 2 * 3), "another reach");
    }

    /// Pass 116e: a Dehaze without held lists its light's candidates and
    /// pauses after them (after the guard's mark and the ops before it),
    /// chooses from the list and plans its steps from the light, keeping it
    /// on the whole frame only; a list past its length reads the picture;
    /// with its light held it plans the steps at once; at amount 0 nothing,
    /// and a negative amount is the veil alone.
    #[test]
    fn dehaze_pauses_to_measure_or_runs_from_its_held_light() {
        let (w, h) = (64u32, 48u32);
        let g = grade(true, 1.0, vec![linear(vec![exposure(), dehaze_op(0.5)])]);
        let plan = grade_run::plan(&g, false, None, w, h, crate::limits::Cap::NONE)
            .unwrap()
            .guarded(false);
        let whole = crate::framing::Window::full(w, h);
        let ctx = HeldCtx::off();
        let (program, report) =
            plan_grade_held(&plan, &whole, GuardSums::DoubleSingle, &ctx).unwrap();
        let kernels = |steps: &[Step]| steps.iter().map(|s| s.kernel).collect::<Vec<_>>();
        assert_eq!(
            kernels(&program.steps),
            [
                Kernel::GuardMark,
                Kernel::Primary,
                Kernel::ZeroWords,
                Kernel::ZeroWords,
                Kernel::LightDark,
                Kernel::MinBlocks,
                Kernel::MinOut,
                Kernel::MinBlocks,
                Kernel::MinOut,
                Kernel::LightHist,
                Kernel::LightCut,
                Kernel::LightList,
                Kernel::GuardStep
            ]
        );
        assert_eq!(program.reads.len(), 1);
        assert!(program.planes >= 3 * u64::from(w * h));
        let read = program.reads.into_iter().next().unwrap();
        // The picture is smaller than the list's floor: it lists all of it.
        let len = 2 + 5 * u64::from(w * h);
        assert_eq!(
            (read.before, read.from, read.op, read.len),
            (12, Scratchpad::Words, Some((0, 0, 1)), len)
        );
        assert!(program.words > len);
        assert!(report.layers[0].stages[0].ops[1].contains("readback"));
        // 3072 px take 4: of five with one dark value, the four lowest
        // indices, whatever order the device listed them in.
        let listed = [9u32, 2, 3000, 40, 7].map(|i| {
            let v = 0.25 + i as f32 / 8000.0;
            (i, 0.5, [v, v + 0.1, v + 0.2])
        });
        let (steps, line) = planned_by(read.then, &light_list(len, 5, &listed));
        let k = kernels(&steps);
        assert_eq!(k.first(), Some(&Kernel::DehazeDark));
        assert_eq!(k.last(), Some(&Kernel::DehazeRecover));
        assert!(line.contains("measured on the CPU"));
        let mean = |c: usize| {
            let sum: f64 = [2u32, 7, 9, 40]
                .iter()
                .map(|&i| {
                    let v = 0.25 + i as f32 / 8000.0;
                    f64::from([v, v + 0.1, v + 0.2][c])
                })
                .sum();
            (sum / 4.0) as f32
        };
        let made = ctx.made.lock().unwrap().clone();
        assert_eq!(made.len(), 1);
        assert_eq!(made[0].path, "grade.layers[0].stages[0].ops[1]");
        let crate::held::Held::Dehaze { light, .. } = made[0].value else {
            panic!("a Dehaze's light");
        };
        assert_eq!(
            light.map(f32::to_bits),
            [0, 1, 2].map(|c| mean(c).to_bits())
        );

        // The same light, held: the steps at once, the same ones.
        let held = crate::held::HeldMeasurements::new(made);
        let given = HeldCtx {
            given: Some(&held),
            ..HeldCtx::off()
        };
        let (program, report) =
            plan_grade_held(&plan, &whole, GuardSums::DoubleSingle, &given).unwrap();
        assert!(program.reads.is_empty());
        assert_eq!(kernels(&program.steps)[2..program.steps.len() - 1], k[..]);
        assert!(report.layers[0].stages[0].ops[1].contains(") held,"));

        // A region measures its own part and keeps nothing; where more
        // pixels reach the cut than the list holds, from the part read back.
        let part = crate::framing::Window {
            x: 8,
            y: 4,
            width: 32,
            height: 20,
            ..whole
        };
        let ctx = HeldCtx::off();
        let (program, _) = plan_grade_held(&plan, &part, GuardSums::DoubleSingle, &ctx).unwrap();
        let read = program.reads.into_iter().next().unwrap();
        let Then::Again {
            from,
            at,
            len,
            then,
        } = (read.then)(&light_list(read.len, 32 * 20 + 1, &[])).unwrap()
        else {
            panic!("the picture is read");
        };
        assert_eq!((from, at, len), (Scratchpad::Working, 0, 32 * 20 * 3));
        let (_, line) = planned_by(then, &vec![0.5f32.to_bits(); 32 * 20 * 3]);
        assert!(line.contains("whole picture read back"));
        assert!(ctx.made.lock().unwrap().is_empty());

        // Amount 0: nothing; a negative amount: the veil.
        for (amount, want) in [(0.0, vec![]), (-0.5, vec![Kernel::DehazeVeil])] {
            let g = grade(true, 1.0, vec![linear(vec![dehaze_op(amount)])]);
            let plan = grade_run::plan(&g, false, None, w, h, crate::limits::Cap::NONE).unwrap();
            let (program, _) =
                plan_grade_held(&plan, &whole, GuardSums::DoubleSingle, &HeldCtx::off()).unwrap();
            if amount == 0.0 {
                assert!(program.steps.is_empty() && program.reads.is_empty());
            } else {
                let read = program.reads.into_iter().next().unwrap();
                let listed = [(0, 0.5, [0.5; 3])];
                let (steps, _) = planned_by(read.then, &light_list(read.len, 1, &listed));
                assert_eq!(kernels(&steps), want);
            }
        }
    }

    #[test]
    fn the_masters_guard_marks_before_the_first_stage_that_runs_and_steps_after_each() {
        let guarded = |g: &Grade| {
            let plan = grade_run::plan(g, false, None, 4, 4, crate::limits::Cap::NONE)
                .unwrap()
                .guarded(false);
            let (steps, report) = plan_grade(&plan, &crate::framing::Window::full(4, 4))
                .map(|(p, r)| (p.steps, r))
                .unwrap();
            (steps.iter().map(|s| s.kernel).collect::<Vec<_>>(), report)
        };
        let identity = GradeOp::Primary(Primary::IDENTITY);
        let (kernels, report) = guarded(&grade(
            true,
            1.0,
            vec![
                // Dispatches nothing: no mark, no step.
                linear(vec![identity.clone()]),
                p3(vec![exposure()]),
                linear(vec![bands()]),
            ],
        ));
        assert_eq!(
            kernels,
            [
                Kernel::GuardMark,
                Kernel::SpaceMove,
                Kernel::Primary,
                Kernel::SpaceMove,
                Kernel::GuardStep,
                Kernel::HslBands,
                Kernel::GuardStep,
            ]
        );
        assert_eq!(report.guarded_pixels, Some(0), "the device counts");
        // Nothing dispatched: nothing guarded, and still a count.
        let (kernels, report) = guarded(&grade(true, 1.0, vec![linear(vec![identity])]));
        assert!(kernels.is_empty());
        assert_eq!(report.guarded_pixels, Some(0));
        // Unguarded: no guard kernels and no count.
        let plan = grade_run::plan(
            &grade(true, 1.0, vec![linear(vec![exposure()])]),
            false,
            None,
            4,
            4,
            crate::limits::Cap::NONE,
        )
        .unwrap();
        let (steps, report) = plan_grade(&plan, &crate::framing::Window::full(4, 4))
            .map(|(p, r)| (p.steps, r))
            .unwrap();
        assert_eq!(steps.len(), 1);
        assert_eq!(report.guarded_pixels, None);
    }

    /// guard.wgsl's decision, transcribed back into Rust f32 word for word
    /// (its double-single and its f32 forms, `fma` as `mul_add`), against
    /// `Guard::colour` on every hard case: the shader's arithmetic checked
    /// on the CPU, without a GPU (Pass 116d's diagnostics).
    #[test]
    fn the_shaders_decision_in_f32_decides_the_hard_cases_as_the_guard() {
        use super::ds::{add, mul};

        let guard = crate::color::pixlrgb::Guard::new();
        let cases = crate::color::pixlrgb::guard_hard_cases();
        for sums in [GuardSums::DoubleSingle, GuardSums::F32] {
            let p = guard_words(&guard, 0, sums);
            let word = |i: usize| f32::from_bits(p[i]);
            let neg = |a: [f32; 2]| [-a[0], -a[1]];
            let dw = |i: usize| [word(i), word(i + 1)];
            let ge0 = |a: [f32; 2]| a[0] > 0.0 || (a[0] == 0.0 && a[1] >= 0.0);
            let le0 = |a: [f32; 2]| a[0] < 0.0 || (a[0] == 0.0 && a[1] <= 0.0);
            let row = |at: usize, r: usize, c: &[f32]| {
                let o = at + 6 * r;
                let s = mul(dw(o), [c[0], 0.0]);
                let s = add(s, mul(dw(o + 2), [c[1], 0.0]));
                add(s, mul(dw(o + 4), [c[2], 0.0]))
            };
            let f_row = |at: usize, r: usize, c: &[f32]| {
                let o = at + 6 * r;
                word(o) * c[0] + word(o + 2) * c[1] + word(o + 4) * c[2]
            };
            let (n_edges, n_inner) = (p[2] as usize, p[3] as usize);
            let (g_xyz, g_rec, g_inner) = (5, 23, 52);
            let ds_colour = |c: &[f32]| -> bool {
                if c.iter().all(|&v| v == 0.0) {
                    return true;
                }
                if (0..3).all(|r| ge0(row(g_rec, r, c))) {
                    return true;
                }
                let x = row(g_xyz, 0, c);
                let y = row(g_xyz, 1, c);
                let s = add(add(x, y), row(g_xyz, 2, c));
                if le0(y) || le0(s) {
                    return false;
                }
                let inside = |at: usize| {
                    ge0(add(
                        add(mul(dw(at), y), neg(mul(dw(at + 2), x))),
                        neg(mul(dw(at + 4), s)),
                    ))
                };
                if (0..n_inner).all(|e| inside(g_inner + 6 * e)) {
                    return true;
                }
                let edges = g_inner + 6 * n_inner;
                (0..n_edges).all(|e| inside(edges + 6 * e))
            };
            let f_colour = |c: &[f32]| -> bool {
                if c.iter().all(|&v| v == 0.0) {
                    return true;
                }
                if (0..3).all(|r| f_row(g_rec, r, c) >= 0.0) {
                    return true;
                }
                let x = f_row(g_xyz, 0, c);
                let y = f_row(g_xyz, 1, c);
                let s = x + y + f_row(g_xyz, 2, c);
                if y <= 0.0 || s <= 0.0 {
                    return false;
                }
                let inside = |at: usize| word(at) * y - word(at + 2) * x - word(at + 4) * s >= 0.0;
                if (0..n_inner).all(|e| inside(g_inner + 6 * e)) {
                    return true;
                }
                let edges = g_inner + 6 * n_inner;
                (0..n_edges).all(|e| inside(edges + 6 * e))
            };
            let mut apart = Vec::new();
            for (i, c) in cases.as_chunks::<3>().0.iter().enumerate() {
                let theirs = if sums == GuardSums::DoubleSingle {
                    ds_colour(c)
                } else {
                    f_colour(c)
                };
                if theirs != guard.colour(c) {
                    apart.push((i, guard.margin(c)));
                }
            }
            eprintln!(
                "{sums:?}: {} of {} decided apart; the first: {:?}",
                apart.len(),
                cases.len() / 3,
                &apart[..apart.len().min(12)]
            );
            if sums == GuardSums::DoubleSingle {
                // The shader's f32 pull against the CPU's f64 one, on every
                // case the guard would pull.
                let (g_from, g_white) = (41, 50);
                let ac = g_inner + 6 * n_inner + 6 * n_edges;
                let pull = |c: &[f32]| -> [f32; 3] {
                    let yy = row(g_xyz, 1, c);
                    if le0(yy) {
                        return [0.0; 3];
                    }
                    let (x, y, z) = (row(g_xyz, 0, c)[0], yy[0], row(g_xyz, 2, c)[0]);
                    let w = [word(g_white), word(g_white + 1)];
                    let d = [x / y - w[0], z / y - w[1]];
                    let mut k = 1.0f32;
                    for i in 0..n_edges {
                        let o = ac + 4 * i;
                        let aw = [word(o), word(o + 1)];
                        let e = [word(o + 2), word(o + 3)];
                        let denom = d[0] * e[1] - d[1] * e[0];
                        if denom == 0.0 {
                            continue;
                        }
                        let along = (aw[0] * e[1] - aw[1] * e[0]) / denom;
                        if along > 0.0 {
                            k = k.min(along);
                        }
                    }
                    let xyz = [y * (w[0] + k * d[0]), y, y * (w[1] + k * d[1])];
                    std::array::from_fn(|r| {
                        let o = g_from + 3 * r;
                        word(o) * xyz[0] + word(o + 1) * xyz[1] + word(o + 2) * xyz[2]
                    })
                };
                let mut worst = (0f32, 0usize);
                for (i, c) in cases.as_chunks::<3>().0.iter().enumerate() {
                    if guard.colour(c) {
                        continue;
                    }
                    let (gpu, cpu) = (pull(c), guard.pulled(c));
                    // Against the pixel's size: the bar is absolute on
                    // values of about that size.
                    let size = cpu.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
                    let rel = (0..3).map(|k| (gpu[k] - cpu[k]).abs()).fold(0f32, f32::max) / size;
                    if rel > worst.0 {
                        worst = (rel, i);
                    }
                }
                eprintln!(
                    "the f32 pull against the CPU's: worst {:.3e} relative, at case {}",
                    worst.0, worst.1
                );
                assert!(
                    worst.0 <= 1e-5,
                    "the f32 pull is {:.3e} of a pixel's size from the CPU's",
                    worst.0
                );
                // A pixel pushed out exactly through a corner of the range
                // lands on that corner, as the CPU's pull puts it.
                let corners = crate::color::pixlrgb::guard_corner_cases();
                let mut at_corners = 0f32;
                for c in corners.as_chunks::<3>().0 {
                    assert!(!guard.colour(c), "{c:?} is pushed out");
                    let (gpu, cpu) = (pull(c), guard.pulled(c));
                    let size = cpu.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
                    at_corners = at_corners
                        .max((0..3).map(|k| (gpu[k] - cpu[k]).abs()).fold(0f32, f32::max) / size);
                }
                eprintln!(
                    "the f32 pull at the range's corners: worst {at_corners:.3e} of the pixel's size"
                );
                assert!(
                    at_corners <= 1e-5,
                    "at a corner the f32 pull is {at_corners:.3e} from the CPU's"
                );
                // Within ~1e-14 of the line only.
                assert!(
                    apart.iter().all(|&(_, m)| m.abs() < 1e-12),
                    "double-single decided {} apart: {:?}",
                    apart.len(),
                    &apart[..apart.len().min(12)]
                );
            }
        }
    }

    /// The guard's words split each f64 into a pair whose sum is the value
    /// to about 48 bits, and the tables' layout is the shader's.
    #[test]
    fn the_guards_words_carry_its_tables() {
        let guard = crate::color::pixlrgb::Guard::new();
        let t = guard.device_tables();
        let w = guard_words(&guard, 7, GuardSums::DoubleSingle);
        assert_eq!(
            &w[..5],
            &[7, 1, t.edges.len() as u32, t.inner.len() as u32, 0]
        );
        let pair =
            |at: usize| f64::from(f32::from_bits(w[at])) + f64::from(f32::from_bits(w[at + 1]));
        for r in 0..3 {
            for c in 0..3 {
                let v = t.to_xyz[r][c];
                assert!((pair(5 + 6 * r + 2 * c) - v).abs() <= v.abs() * 1e-14);
            }
        }
        let lines = 5 + 18 + 18 + 9 + 2;
        let first_edge = lines + 6 * t.inner.len();
        for k in 0..3 {
            let v = t.edges[0][k];
            assert!((pair(first_edge + 2 * k) - v).abs() <= v.abs().max(1e-30) * 1e-14);
        }
        assert_eq!(
            w.len(),
            first_edge + 6 * t.edges.len() + 4 * t.range_ac.len()
        );
        assert_eq!(guard_words(&guard, 7, GuardSums::F32)[1], 0);
    }

    fn spec(width: u32, height: u32, sample: GpuSample, alpha: bool) -> GpuFrameSpec {
        GpuFrameSpec {
            width,
            height,
            sample,
            alpha,
        }
    }

    fn field(r: Result<(), PixlError>) -> String {
        match r {
            Err(PixlError::InvalidRequest { field, .. }) => field,
            other => panic!("expected a refusal by field, got {other:?}"),
        }
    }

    fn f16s(values: &[f32]) -> Vec<u8> {
        values
            .iter()
            .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
            .collect()
    }

    fn f32s(values: &[f32]) -> Vec<u8> {
        values.iter().flat_map(|v| v.to_le_bytes()).collect()
    }

    #[test]
    fn a_frame_is_checked_before_the_device() {
        let rgb = f16s(&[0.5, 1.5, -0.25, 0.0, 2.0, 60000.0]);
        assert!(check_frame(&spec(2, 1, GpuSample::F16, false), &rgb).is_ok());
        assert_eq!(
            field(check_frame(&spec(0, 1, GpuSample::F16, false), &[])),
            "gpu_frame.width"
        );
        assert_eq!(
            field(check_frame(&spec(1, 0, GpuSample::F16, false), &[])),
            "gpu_frame.height"
        );
        // Two pixels' bytes for a frame of three, and the F32 reading of F16 bytes.
        assert_eq!(
            field(check_frame(&spec(3, 1, GpuSample::F16, false), &rgb)),
            "pixels"
        );
        assert_eq!(
            field(check_frame(&spec(2, 1, GpuSample::F32, false), &rgb)),
            "pixels"
        );
        // A sample that isn't a number, in either width.
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let e = check_frame(&spec(1, 1, GpuSample::F32, false), &f32s(&[0.0, bad, 0.0]));
            assert_eq!(field(e), "pixels");
            let e = check_frame(&spec(1, 1, GpuSample::F16, false), &f16s(&[0.0, 0.0, bad]));
            assert_eq!(field(e), "pixels");
        }
        // Alpha in 0..=1; colour above 1 and below 0 is the working space's.
        let rgba = |a: f32| f32s(&[4.0, -1.0, 0.5, a]);
        assert!(check_frame(&spec(1, 1, GpuSample::F32, true), &rgba(1.0)).is_ok());
        assert!(check_frame(&spec(1, 1, GpuSample::F32, true), &rgba(0.0)).is_ok());
        assert_eq!(
            field(check_frame(&spec(1, 1, GpuSample::F32, true), &rgba(1.5))),
            "pixels"
        );
        assert_eq!(
            field(check_frame(&spec(1, 1, GpuSample::F32, true), &rgba(-0.1))),
            "pixels"
        );
    }

    #[test]
    fn a_refusal_names_the_first_bad_sample() {
        let bytes = f32s(&[0.0, 0.0, 0.0, 0.0, f32::NAN, 0.0, f32::NAN, 0.0, 0.0]);
        let Err(PixlError::InvalidRequest { detail, .. }) =
            check_frame(&spec(3, 1, GpuSample::F32, false), &bytes)
        else {
            panic!("a NaN is refused");
        };
        assert!(
            detail.starts_with("sample 4 (pixel 1, channel 1)"),
            "{detail}"
        );
    }

    #[cfg(not(feature = "gpu"))]
    #[test]
    fn without_the_gpu_feature_no_frame_uploads() {
        let session = Arc::new(GpuSession {
            id: 0,
            adapter: "test (no device)".into(),
            backend: GpuBackend::Metal,
            open_ms: 0.0,
        });
        let up = GpuFrame::upload(session, spec(1, 1, GpuSample::F32, false), &f32s(&[0.0; 3]));
        assert!(matches!(up, Err(PixlError::NotImplemented { .. })));
    }

    #[test]
    fn a_dispatch_is_sized_by_its_thread_count() {
        assert_eq!(grid(0, 65535), Some([0, 0]));
        assert_eq!(grid(1, 65535), Some([1, 1]));
        assert_eq!(grid(256, 65535), Some([1, 1]));
        assert_eq!(grid(257, 65535), Some([2, 1]));
        // Folded into a second row past the longest side.
        assert_eq!(grid(256 * 10, 4), Some([4, 3]));
        assert_eq!(grid(256 * 17, 4), None);
        // Playroom's proxy fits one row of 65 535 groups twice over.
        assert_eq!(grid(2560 * 1707, 65535), Some([17070, 1]));
    }

    #[test]
    fn a_read_cuts_the_steps_where_it_stands_and_out_of_order_is_refused() {
        let step = |n: u32| Step {
            kernel: Kernel::Tone,
            words: vec![n],
        };
        let read = |before: usize| Read {
            before,
            from: Scratchpad::Counters,
            at: SPARE_COUNTERS,
            len: 2,
            op: None,
            then: Box::new(|_| {
                Ok(Then::Steps {
                    steps: Vec::new(),
                    line: None,
                })
            }),
        };
        let program = |reads: Vec<Read>| Program {
            steps: (0..5).map(step).collect(),
            reads,
            tallies: Vec::new(),
            planes: 0,
            words: 0,
            counters: COUNTER_WORDS,
        };
        let cut = |p: Program| {
            let (runs, reads) = p.into_runs().unwrap();
            assert_eq!(runs.len(), reads.len() + 1);
            runs.iter()
                .map(|r| r.iter().map(|s| s.words[0]).collect::<Vec<_>>())
                .collect::<Vec<_>>()
        };
        assert_eq!(
            cut(Program::steps((0..3).map(step).collect())),
            [vec![0, 1, 2]]
        );
        assert_eq!(
            cut(program(vec![read(2), read(4)])),
            [vec![0, 1], vec![2, 3], vec![4]]
        );
        assert_eq!(
            cut(program(vec![read(0), read(0), read(5)])),
            [vec![], vec![], vec![0, 1, 2, 3, 4], vec![]]
        );
        for bad in [vec![read(3), read(2)], vec![read(6)]] {
            assert!(matches!(
                program(bad).into_runs(),
                Err(PixlError::Invariant { .. })
            ));
        }
    }

    #[test]
    fn a_local_laplacian_base_plans_its_pyramid_then_reads_its_range() {
        let laplacian = ToneBase::LocalLaplacian(LocalLaplacianBase {
            radius: 0.5,
            sigma: 0.1,
            spacing: 0.05,
        });
        let g = grade(
            true,
            1.0,
            vec![linear(vec![
                exposure(),
                tone(Some(laplacian), None),
                exposure(),
            ])],
        );
        for guarded in [false, true] {
            let plan = grade_run::plan(&g, false, None, 16, 12, crate::limits::Cap::NONE).unwrap();
            let plan = if guarded { plan.guarded(false) } else { plan };
            let (program, report) =
                plan_grade(&plan, &crate::framing::Window::full(16, 12)).unwrap();
            assert_eq!(program.reads.len(), 1);
            let read = &program.reads[0];
            assert_eq!(read.op, Some((0, 0, 1)));
            assert_eq!(
                (read.from, read.at, read.len),
                (Scratchpad::Counters, SPARE_COUNTERS, 2)
            );
            assert!(program.planes > 16 * 12);
            // The read stands right after the range, before the second
            // exposure: Tone runs there, once the levels are planned.
            let kernels: Vec<Kernel> = program.steps.iter().map(|s| s.kernel).collect();
            assert_eq!(kernels[read.before - 1], Kernel::LlRange);
            assert_eq!(kernels[read.before], Kernel::Primary);
            assert_eq!(kernels.iter().filter(|&&k| k == Kernel::Tone).count(), 0);
            assert_eq!(kernels.first() == Some(&Kernel::GuardMark), guarded);
            assert!(report.layers[0].stages[0].ops[1].contains("local Laplacian"));
        }
    }
}
