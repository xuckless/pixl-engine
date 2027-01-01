//! `segment()`: coverage planes from a fixed-class segmentation model.
//!
//! A segmentation model answers "where is the subject / the sky / the
//! person" as probability planes on its own small grid. `segment` shows it
//! the whole frame exactly as the request describes — decoded, oriented,
//! moved into the model's colour space, resized onto the model's grid with
//! the named kernel and fit, scaled and normalised — runs it once, turns the
//! named output planes into `0..=1` with the named activation, and brings
//! each back to the frame's full resolution, resampled or guided by the
//! frame's own luminance. Each plane comes back as a 16-bit greyscale PNG the
//! size of the oriented frame: exactly what `MaskShape::Raster` takes, so a
//! host caches it and hands it back to `convert` as a mask component.
//!
//! Every choice is the caller's: the model and how it runs, its colour space,
//! its input tensor, the grid size and how the frame is fitted to it, the
//! kernel that resizes, the per-image scaling the model was trained with,
//! which output planes mean what and their activation, and how the planes
//! reach the frame. Nothing is picked and nothing is cached between calls;
//! a model the caller wants kept loaded is the caller's `ModelSession`.
//!
//! The plane describes the **oriented, uncropped frame** — the frame a
//! `convert` with `framing.orientation` set to the same value grades — so a
//! returned plane passes `MaskShape::Raster`'s aspect check and selects the
//! same pixels at any output size. `plane_longest` makes it at a smaller
//! size of the same aspect (a host's preview), straight from the model's
//! grid; `cancel` stops the call between its stages and the model mid-run.

use crate::ai::{ModelRan, ModelRef, ModelSpace, TensorLayout, TensorSpec};
use crate::color::grade::Rgb;
use crate::error::PixlError;
use crate::request::{PngCompression, PngFilter, Resampler};

/// The PNG encoder's two knobs, as `Encode::Png` has them.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlanePng {
    /// How hard deflate works.
    pub compression: PngCompression,
    /// The scanline filter.
    pub filter: PngFilter,
}

/// The kind of segmentation model.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Segmenter {
    /// A model that answers fixed classes — subject, sky, person — from the
    /// image alone.
    Classes(ClassSegmenter),
}

/// A fixed-class segmentation model, described.
///
/// The frame is shown to it once, whole: moved into `model_space` (clipped
/// into `0..=1`, or `−1..=1` through the curve of `ModelSpace::PixlRgb`,
/// and counted), resized onto the grid `size` and `fit`
/// describe with `resampler` (clipped again: a kernel rings past the ends at
/// hard edges; counted with the rest), divided as `scale` says, the
/// letterbox (if any) filled, and packed through `input`'s mean and std.
/// A grey frame is shown as three equal channels; alpha is not shown at all —
/// a transparent pixel is segmented as its colour.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ClassSegmenter {
    /// The model file and where it runs.
    pub model: ModelRef,
    /// The encoding the frame is moved into.
    pub model_space: ModelSpace,
    /// The image tensor, the model's only input.
    pub input: TensorSpec,
    /// How samples are divided before `input`'s mean and std.
    pub scale: InputScale,
    /// The grid the frame is resized onto.
    pub size: SegmentSize,
    /// How the frame is placed on the grid.
    pub fit: SegmentFit,
    /// The kernel that takes the frame onto the grid. `Resampler::Ai` is
    /// refused.
    pub resampler: Resampler,
    /// The output tensors to read and the planes in each. At least one.
    pub outputs: Vec<PlaneSource>,
}

/// A per-image scaling some models were trained with, applied to the
/// resized frame before the tensor's mean and std.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum InputScale {
    /// The `0..=1` samples as they are.
    Unit,
    /// Every sample divided by the largest sample of the resized frame (all
    /// three channels, the letterbox excluded), so a dark frame is shown
    /// stretched to full range: U²-Net's `ToTensorLab` and rembg do this. A
    /// black frame stays black. The report states the divisor.
    ImageMax,
}

/// The grid the model is shown.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum SegmentSize {
    /// Exactly `width × height` (`8..=8192` each), as a fixed-shape export
    /// takes.
    Fixed {
        /// Grid width in pixels, 8..=8192.
        width: u32,
        /// Grid height in pixels, 8..=8192.
        height: u32,
    },
    /// The frame scaled so its longer side is `longest` (`8..=8192`), the
    /// shorter `round(side × longest / longer)`; the grid is each side rounded
    /// up to a multiple of `multiple` (`1..=longest`). For a model with
    /// dynamic spatial dimensions.
    LongestSide {
        /// The longer side's length in pixels, 8..=8192.
        longest: u32,
        /// Each side is rounded up to a multiple of this, `1..=longest`.
        multiple: u32,
    },
}

/// How the frame is placed on the grid.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum SegmentFit {
    /// Resized to the whole grid, the aspect not kept (U²-Net and rembg
    /// stretch to 320²). With `LongestSide` the frame is stretched by less
    /// than `multiple` pixels a side.
    Stretch,
    /// The aspect kept: scaled to fit inside the grid (sides rounded,
    /// at least one pixel), placed at `anchor`, the rest filled with `fill`
    /// — in the values the model is shown after `scale`, before the tensor's
    /// mean and std.
    Letterbox {
        /// The colour of the spare grid, in the values shown to the model
        /// after `scale`.
        fill: Rgb,
        /// Where the frame sits.
        anchor: LetterboxAnchor,
    },
}

/// Where a letterboxed frame sits on the grid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum LetterboxAnchor {
    /// The spare columns and rows split evenly, the odd one right and below.
    Centre,
    /// At the grid's top-left corner (SAM's convention).
    TopLeft,
}

/// Which planes of one output tensor to keep, and how its values become
/// `0..=1`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneSource {
    /// The output tensor's name. It must be a batch of one, rank 4, `f32` or
    /// `f16` — or rank 3, `[1, H, W]`, read as one plane (index 0) whatever
    /// `layout` says (a depth model's answer); its grid may be any size — it
    /// is taken to cover the same field as the input grid.
    pub tensor: String,
    /// Where its class axis sits.
    pub layout: TensorLayout,
    /// How the tensor's values become `0..=1`.
    pub activation: Activation,
    /// What the planes' values measure, stated by the caller and echoed on
    /// every [`SegmentPlane`] it gives. A depth model's answer is `Depth` or
    /// `Disparity`; its plane goes to a [`DepthRange`] as a
    /// [`RasterRef::PngBytes`] with the same quantity.
    ///
    /// [`DepthRange`]: crate::color::mask::DepthRange
    /// [`RasterRef::PngBytes`]: crate::color::mask::RasterRef::PngBytes
    pub quantity: PlaneQuantity,
    /// At least one.
    pub planes: Vec<PlaneName>,
}

/// What a plane's values measure.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PlaneQuantity {
    /// How much of each pixel belongs to the plane's class, `0..=1`.
    Coverage,
    /// Larger is farther, normalised by the activation (relative, never
    /// metres).
    Depth,
    /// Larger is nearer (inverse depth), normalised by the activation:
    /// what relative monocular models such as Depth Anything answer.
    Disparity,
}

impl PlaneQuantity {
    /// The [`DepthQuantity`] a [`DepthRange`] reading this plane states;
    /// `None` for `Coverage`.
    ///
    /// [`DepthQuantity`]: crate::color::mask::DepthQuantity
    /// [`DepthRange`]: crate::color::mask::DepthRange
    pub fn depth(self) -> Option<crate::color::mask::DepthQuantity> {
        use crate::color::mask::DepthQuantity;
        match self {
            PlaneQuantity::Coverage => None,
            PlaneQuantity::Depth => Some(DepthQuantity::Depth),
            PlaneQuantity::Disparity => Some(DepthQuantity::Disparity),
        }
    }
}

/// One plane of an output tensor, and the name the report gives it.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PlaneName {
    /// The indices on the tensor's class axis, at least one, each once. The
    /// plane is their planes through the activation, summed in this order —
    /// a group of classes as one plane (ADE20K's tree, grass, plant, flower
    /// and palm as `"vegetation"`). More than one is refused unless the
    /// activation is `Softmax` or `None`: a sum of sigmoids or of stretched
    /// ranges is not a share of the pixel.
    pub indices: Vec<u32>,
    /// Unique across the request, non-empty: `"subject"`, `"sky"`.
    pub name: String,
}

/// How a tensor's values become `0..=1`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum Activation {
    /// Already probabilities. Values outside `0..=1` are clamped and counted.
    None,
    /// `1 / (1 + e^−v)`, for logits.
    Sigmoid,
    /// `e^(v_k − m) / Σ_c e^(v_c − m)` across the whole class axis at each
    /// grid pixel, `m` the pixel's largest value — for mutually exclusive
    /// classes.
    Softmax,
    /// `(v − min) / (max − min)`, the minimum and maximum over the plane's
    /// grid pixels that the frame covers — U²-Net's `normPRED`, which rembg
    /// applies too. A frame with nothing salient is stretched to full range
    /// all the same; the report's `raw_min`/`raw_max` tell the two apart. A
    /// constant plane is 0.
    MinMax,
}

/// How a plane on the model's grid reaches the frame.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum PlaneUpsample {
    /// Resampled with `kernel` (`Resampler::Ai` refused). A kernel that
    /// rings (`CatmullRom`, `Lanczos3`) is clamped into `0..=1` and counted.
    Resample {
        /// The resampling kernel; `Ai` is refused.
        kernel: Resampler,
    },
    /// He & Sun's fast guided filter: on the grid, over the frame's part of
    /// it, `a` and `b` of the guided filter of the plane by the luminance the
    /// model was shown (BT.709 on the model-space values, before `scale`),
    /// with boxes of `radius × the grid content's shorter side` pixels
    /// (`0 < radius ≤ 0.25`; it must come to at least one grid pixel) and
    /// regularisation `epsilon` (`> 0`, in luminance²); `a` and `b` are
    /// resampled bilinearly to the frame, and the plane is `a · Y + b` with
    /// `Y` the frame's own full-resolution luminance — so the plane's edges
    /// land on the frame's edges instead of the grid's. Clamped into `0..=1`
    /// and counted.
    Guided {
        /// Box radius as a fraction of the grid content's shorter side, above
        /// 0 and at most 0.25.
        radius: f32,
        /// Regularisation in luminance squared, above 0.
        epsilon: f32,
    },
}

/// What a segmentation found, and how.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SegmentReport {
    /// One per requested plane, in request order (tensors, then planes).
    pub planes: Vec<SegmentPlane>,
    /// The oriented frame: every plane's size.
    pub frame_width: u32,
    /// The frame's height in pixels.
    pub frame_height: u32,
    /// The model that ran.
    pub model: ModelRan,
    /// The space the model was shown, described.
    pub model_space: String,
    /// The grid the model was shown.
    pub grid_width: u32,
    /// The grid's height in pixels.
    pub grid_height: u32,
    /// Where the frame sits on that grid (the whole grid for `Stretch`).
    pub content: GridRect,
    /// Samples clipped into `0..=1` on the way to the model: colour the model
    /// space cannot say, and the resizing kernel's overshoot.
    pub input_clipped: u64,
    /// `InputScale::ImageMax`'s divisor; `None` for `Unit` or a black frame.
    pub input_divisor: Option<f32>,
    /// A grey frame shown as three equal channels.
    pub grey_as_rgb: bool,
    /// Decoding the source, in milliseconds.
    pub decode_ms: u64,
    /// Building the session, provider compilation included; 0 on a caller's
    /// `ModelSession`.
    pub model_load_ms: u64,
    /// On a caller's `ModelSession`, how long the call waited for it.
    pub session_wait_ms: Option<u64>,
    /// Running the model, in milliseconds.
    pub model_ms: u64,
    /// Activation, upsampling and encoding, every plane.
    pub planes_ms: u64,
    /// Every plane's size: the frame's, or `plane_longest`'s.
    pub plane_width: u32,
    /// Every plane's height in pixels.
    pub plane_height: u32,
    /// The rectangle of the frame the model was shown, in frame pixels: the
    /// request's `region`, or the whole frame.
    pub shown: crate::color::mask::MaskBounds,
    /// The plane pixels the shown rectangle covers (those whose centres lie
    /// inside it): every sample outside it is 0. The whole plane without a
    /// region; `shown` itself at the frame's size.
    pub shown_in_plane: crate::color::mask::MaskBounds,
}

/// A rectangle of the model's grid, in grid pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct GridRect {
    /// Left edge, in grid pixels.
    pub x: u32,
    /// Top edge, in grid pixels.
    pub y: u32,
    /// Width, in grid pixels.
    pub width: u32,
    /// Height, in grid pixels.
    pub height: u32,
}

/// One coverage plane.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub struct SegmentPlane {
    /// The requested plane's name.
    pub name: String,
    /// The output tensor it came from.
    pub tensor: String,
    /// The request's [`PlaneName::indices`], echoed.
    pub indices: Vec<u32>,
    /// The request's [`PlaneSource::quantity`], echoed.
    pub quantity: PlaneQuantity,
    /// `plane_width × plane_height`, one channel, 16 bits: each value
    /// `round(v × 65535)`, rounded once. A mask raster as it stands.
    pub png: Vec<u8>,
    /// The plane's mean, `0..=1`.
    pub coverage: f64,
    /// The tensor's values over the grid pixels the frame covers, before
    /// the activation.
    pub raw_min: f32,
    /// The highest tensor value over the grid pixels the frame covers, before
    /// the activation.
    pub raw_max: f32,
    /// Samples clamped into `0..=1` after the activation and the upsample.
    pub clamped: u64,
    /// With `bounds_at`, the smallest rectangle holding every sample
    /// written at or above it: `round(v × 65535) ≥ ⌈t × 65535⌉`, in frame
    /// pixels — on a plane smaller than the frame, every frame pixel its
    /// selected pixels cover (`⌊x · frame / plane⌋` to `⌈(x + w) · frame /
    /// plane⌉`). `None` when nothing reaches it, or without `bounds_at`.
    pub bounds: Option<crate::color::mask::MaskBounds>,
}

/// A segmentation of a frame already read: [`SegmentRequest`]'s fields
/// past its source, each as that field states it. What the graph's
/// `Segment` node runs on its image.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct SegmentFrame {
    /// As [`SegmentRequest::region`].
    pub region: Option<crate::framing::Region>,
    /// The model that segments.
    pub segmenter: Segmenter,
    /// As [`SegmentRequest::upsample`].
    pub upsample: PlaneUpsample,
    /// Snap each plane to the frame's edges, guided by the frame as the
    /// model was shown it: RGB `0..=1`, or under `ModelSpace::PixlRgb` the
    /// curve-encoded `−1..=1`, negative only below black or out of gamut.
    pub refine: Option<crate::color::mask::Refine>,
    /// As [`SegmentRequest::bounds_at`].
    pub bounds_at: Option<f32>,
    /// As [`SegmentRequest::png`].
    pub png: PlanePng,
    /// As [`SegmentRequest::plane_longest`].
    pub plane_longest: Option<u32>,
}

impl SegmentFrame {
    /// Every field by itself, and the segmenter's model against `sessions`.
    pub(crate) fn validate(
        &self,
        sessions: &[std::sync::Arc<super::session::ModelSession>],
    ) -> Result<(), PixlError> {
        match &self.segmenter {
            Segmenter::Classes(s) => s.validate("segmenter")?,
        }
        let uses = match &self.segmenter {
            Segmenter::Classes(s) => [(&s.model, "segmenter.model".to_string())],
        };
        super::session::check(sessions, &uses)?;
        if let Some(r) = &self.region {
            validate_region(r, "a segmentation shows exactly the rectangle named")?;
        }
        self.upsample.validate()?;
        validate_bounds_at(self.bounds_at)?;
        validate_plane_longest(self.plane_longest)
    }
}

/// A region a model is shown, by its fields alone: margin 0 (`region.margin`;
/// `why` says why), at least one pixel each way (`region`). Whether it lies
/// inside the frame is checked once the frame is known.
pub(crate) fn validate_region(r: &crate::framing::Region, why: &str) -> Result<(), PixlError> {
    if r.margin != 0 {
        return Err(PixlError::invalid(
            "region.margin",
            format!("must be 0: {why}, got {}", r.margin),
        ));
    }
    if r.width == 0 || r.height == 0 {
        return Err(PixlError::invalid(
            "region",
            format!(
                "must be at least one pixel each way, got {}×{}",
                r.width, r.height
            ),
        ));
    }
    Ok(())
}

/// The plane pixels a frame rectangle covers: those whose centres lie
/// inside it — column `i` when `x ≤ (i + ½) · fw / pw < x + w`, in exact
/// integers — as `(x, y, width, height)` on the `pw × ph` plane. At the
/// frame's own size it is the rectangle itself. Refused by `plane_longest`
/// when the rectangle covers no plane pixel's centre.
pub(crate) fn rect_in_plane(
    (x, y, w, h): (u32, u32, u32, u32),
    (fw, fh): (u32, u32),
    (pw, ph): (u32, u32),
) -> Result<(u32, u32, u32, u32), PixlError> {
    // The first column whose centre is at or past frame column `v`:
    // the least i ≥ 0 with (2i + 1)·f ≥ 2v·p.
    let first = |v: u32, f: u32, p: u32| -> u32 {
        let need = 2 * v as u64 * p as u64;
        let f = f as u64;
        if need <= f {
            0
        } else {
            ((need - f).div_ceil(2 * f)).min(p as u64) as u32
        }
    };
    let (x0, x1) = (first(x, fw, pw), first(x + w, fw, pw));
    let (y0, y1) = (first(y, fh, ph), first(y + h, fh, ph));
    if x1 <= x0 || y1 <= y0 {
        return Err(PixlError::invalid(
            "plane_longest",
            format!(
                "the {w}×{h} region at ({x}, {y}) covers no pixel's centre of the {pw}×{ph} plane; make the plane larger or the region wider"
            ),
        ));
    }
    Ok((x0, y0, x1 - x0, y1 - y0))
}

/// The size a plane is made at: the frame's own (`None`), or the frame
/// scaled so its longer side is `longest` — the shorter `round(short ×
/// longest / long)`, halves up, at least one pixel — so the plane keeps the
/// frame's aspect and passes `MaskShape::Raster`'s check against the frame.
/// `longest` equal to the longer side is the frame's size exactly; above it
/// is refused, since a plane holds nothing a frame pixel does not.
pub(crate) fn plane_size(
    (fw, fh): (u32, u32),
    longest: Option<u32>,
) -> Result<(u32, u32), PixlError> {
    let Some(l) = longest else {
        return Ok((fw, fh));
    };
    let long = fw.max(fh);
    if l == 0 || l > long {
        return Err(PixlError::invalid(
            "plane_longest",
            format!(
                "must be 1–{long}, the frame's longer side ({fw}×{fh}), got {l}; a plane is never larger than its frame"
            ),
        ));
    }
    let short =
        |s: u32| ((2 * s as u64 * l as u64 + long as u64) / (2 * long as u64)).max(1) as u32;
    Ok(if fw >= fh {
        (l, short(fh))
    } else {
        (short(fw), l)
    })
}

/// `plane_longest`: at least one pixel. Its upper bound, the frame's longer
/// side, is checked once the frame is known ([`plane_size`]).
pub(crate) fn validate_plane_longest(longest: Option<u32>) -> Result<(), PixlError> {
    match longest {
        Some(0) => Err(PixlError::invalid(
            "plane_longest",
            "must be at least 1, and at most the frame's longer side",
        )),
        _ => Ok(()),
    }
}

/// `bounds_at`: a threshold in `0 < t ≤ 1`, or none.
pub(crate) fn validate_bounds_at(t: Option<f32>) -> Result<(), PixlError> {
    match t {
        Some(t) if !(t.is_finite() && t > 0.0 && t <= 1.0) => Err(PixlError::invalid(
            "bounds_at",
            format!("must be above 0 and at most 1, got {t}"),
        )),
        _ => Ok(()),
    }
}

impl PlaneUpsample {
    /// The kernel or the guided filter's numbers, refused by `upsample.*`.
    pub(crate) fn validate(&self) -> Result<(), PixlError> {
        match *self {
            PlaneUpsample::Resample {
                kernel: Resampler::Ai,
            } => Err(PixlError::invalid(
                "upsample.kernel",
                "an upscaling model enlarges pictures, not coverage planes — name a kernel",
            )),
            PlaneUpsample::Resample { .. } => Ok(()),
            PlaneUpsample::Guided { radius, epsilon } => {
                if !(radius.is_finite() && radius > 0.0 && radius <= 0.25) {
                    return Err(PixlError::invalid(
                        "upsample.radius",
                        format!(
                            "must be above 0 and at most 0.25 of the grid content's shorter side, got {radius}"
                        ),
                    ));
                }
                if !(epsilon.is_finite() && epsilon > 0.0) {
                    return Err(PixlError::invalid(
                        "upsample.epsilon",
                        format!("must be finite and above 0, got {epsilon}"),
                    ));
                }
                Ok(())
            }
        }
    }
}

impl ClassSegmenter {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        self.model.validate(&format!("{field}.model"))?;
        self.model_space.validate(&format!("{field}.model_space"))?;
        self.input.validate(&format!("{field}.input"))?;
        if self.resampler == Resampler::Ai {
            return Err(PixlError::invalid(
                &format!("{field}.resampler"),
                "the frame is taken down to the model's grid with a kernel — name one",
            ));
        }
        super::grid::validate(self.size, self.fit, field)?;
        if self.outputs.is_empty() {
            return Err(PixlError::invalid(
                &format!("{field}.outputs"),
                "name at least one output tensor and its planes",
            ));
        }
        let mut names: Vec<&str> = Vec::new();
        for (i, o) in self.outputs.iter().enumerate() {
            let at = format!("{field}.outputs[{i}]");
            if o.tensor.is_empty() {
                return Err(PixlError::invalid(
                    &format!("{at}.tensor"),
                    "must name an output tensor of the model",
                ));
            }
            if o.quantity != PlaneQuantity::Coverage && o.activation == Activation::Softmax {
                return Err(PixlError::invalid(
                    &format!("{at}.activation"),
                    "a softmax shares each pixel among classes, so its planes are coverage — a depth answer takes MinMax, Sigmoid or None; or the planes are coverage: say so in quantity",
                ));
            }
            if o.planes.is_empty() {
                return Err(PixlError::invalid(
                    &format!("{at}.planes"),
                    "name at least one plane of the tensor",
                ));
            }
            for (j, p) in o.planes.iter().enumerate() {
                if p.name.is_empty() {
                    return Err(PixlError::invalid(
                        &format!("{at}.planes[{j}].name"),
                        "must be non-empty",
                    ));
                }
                if names.contains(&p.name.as_str()) {
                    return Err(PixlError::invalid(
                        &format!("{at}.planes[{j}].name"),
                        format!("`{}` names another plane already", p.name),
                    ));
                }
                if p.indices.is_empty() {
                    return Err(PixlError::invalid(
                        &format!("{at}.planes[{j}].indices"),
                        "name at least one plane of the tensor",
                    ));
                }
                if let Some(k) = p
                    .indices
                    .iter()
                    .enumerate()
                    .find_map(|(i, k)| p.indices[..i].contains(k).then_some(k))
                {
                    return Err(PixlError::invalid(
                        &format!("{at}.planes[{j}].indices"),
                        format!("plane {k} of `{}` is named twice in one plane", o.tensor),
                    ));
                }
                if p.indices.len() > 1
                    && !matches!(o.activation, Activation::Softmax | Activation::None)
                {
                    return Err(PixlError::invalid(
                        &format!("{at}.planes[{j}].indices"),
                        format!(
                            "a plane summed from {} classes needs Softmax or None: a sum under {:?} is not a share of the pixel",
                            p.indices.len(),
                            o.activation
                        ),
                    ));
                }
                if o.planes[..j].iter().any(|q| q.indices == p.indices) {
                    return Err(PixlError::invalid(
                        &format!("{at}.planes[{j}].indices"),
                        format!("planes {:?} of `{}` are named twice", p.indices, o.tensor),
                    ));
                }
                names.push(&p.name);
            }
        }
        Ok(())
    }
}

pub(crate) use run::segment_frame;

mod run {
    use std::time::Instant;

    use super::*;
    use crate::ai::frame::{self, FullLuma, GridIn, GuideRef};
    use crate::ai::pack;
    use crate::ai::port::Tensor;
    use crate::ai::runtime::run_until_cancelled;
    use crate::ai::session::{Sessions, acquire};
    use crate::cancel::Cancel;

    /// [`super::segment`] on a frame already read.
    pub(crate) fn segment_frame(
        frame: crate::analysis_frame::LinearFrame,
        on: SegmentFrame,
        threads: usize,
        limits: Option<&crate::limits::Limits>,
        sessions: &[std::sync::Arc<crate::ai::session::ModelSession>],
        cancel: Cancel,
    ) -> Result<SegmentReport, PixlError> {
        let SegmentFrame {
            region,
            segmenter,
            upsample,
            refine,
            bounds_at,
            png,
            plane_longest,
        } = on;
        let Segmenter::Classes(seg) = &segmenter;
        let field = "segmenter";
        if let Some(r) = &refine {
            r.validate("refine")?;
        }
        let shown = frame::show_with(
            frame,
            GridIn {
                model_space: seg.model_space,
                scale: seg.scale,
                size: seg.size,
                fit: seg.fit,
                resampler: seg.resampler,
                field,
            },
            matches!(upsample, PlaneUpsample::Guided { .. }),
            region.as_ref().map(|r| (r.x, r.y, r.width, r.height)),
            refine.is_some(),
            limits,
            threads,
            cancel,
        )?;
        let geo = shown.geo;
        let c = geo.content;
        let plane = plane_size(shown.frame, plane_longest)?;
        let rect = shown.shown_rect;
        let whole = rect == (0, 0, shown.frame.0, shown.frame.1);
        // The plane pixels the model's answer is brought to (OBS-6): the
        // whole plane, or the region's own.
        let inner = if whole {
            (0, 0, plane.0, plane.1)
        } else {
            rect_in_plane(rect, shown.frame, plane)?
        };
        let inner_size = (inner.2, inner.3);
        let shown_size = (rect.2, rect.3);

        // The model, once.
        cancel.check("model")?;
        let (mut session, loaded) = acquire(
            &seg.model,
            Sessions::of(sessions),
            &format!("{field}.model"),
            (cancel, "model"),
        )?;
        crate::ai::runtime::check_pinned_space(
            &session,
            &seg.model_space,
            &format!("{field}.model_space"),
        )?;
        frame::check_image_input(
            &session,
            &seg.input,
            geo,
            field,
            "a fixed-class segmenter is shown the image alone",
        )?;
        for (i, o) in seg.outputs.iter().enumerate() {
            frame::check_float_output(
                &session,
                &o.tensor,
                &format!("{field}.outputs[{i}].tensor"),
            )?;
        }
        let (gw, gh) = (geo.gw as usize, geo.gh as usize);
        let shape = match seg.input.layout {
            TensorLayout::Nchw => vec![1usize, 3, gh, gw],
            TensorLayout::Nhwc => vec![1usize, gh, gw, 3],
        };
        let packed = pack(&shown.grid, gw, gh, &seg.input, &[]);
        let feed = vec![Tensor::floats(
            &seg.input.name,
            shape,
            packed,
            seg.input.element,
        )];
        let wanted: Vec<&str> = seg.outputs.iter().map(|o| o.tensor.as_str()).collect();
        let ran = Instant::now();
        // Every answer read out, and the session let go before the planes
        // are made: a caller's session is held only while the model runs.
        let answers = run_until_cancelled(&mut session, feed, &wanted, cancel, "model")?
            .into_iter()
            .zip(&seg.outputs)
            .enumerate()
            .map(|(i, (answered, source))| {
                frame::read_answer(answered, source, &format!("{field}.outputs[{i}]"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let model_ms = ran.elapsed().as_millis() as u64;
        drop(session);

        // Each plane to the frame, or to its preview size.
        let planes_started = Instant::now();
        // The guide's full luminance is the shown rectangle's.
        let luma = match &shown.guide {
            Some(g) if inner_size != shown_size => Some(frame::luma_at(
                FullLuma::F32(&g.full),
                shown_size,
                inner_size,
                threads,
            )?),
            _ => None,
        };
        let guide = shown.guide.as_ref().map(|g| GuideRef {
            full: FullLuma::F32(luma.as_deref().unwrap_or(&g.full)),
            low: &g.low,
        });
        // The picture a refine reads, at the planes' size (Pass 127b): the
        // shown rectangle's pixels.
        let colour = match (&refine, &shown.kept) {
            (Some(_), Some(k)) if !whole || plane != shown.frame => {
                let cut = if whole {
                    k.clone()
                } else {
                    frame::cut_rect(k, shown.frame.0, rect)
                };
                Some(crate::resize::resize_f32(
                    cut,
                    shown_size.0,
                    shown_size.1,
                    3,
                    inner_size.0,
                    inner_size.1,
                    Resampler::Bilinear,
                    threads,
                )?)
            }
            _ => None,
        };
        let refine = match (&refine, &shown.kept) {
            (Some(r), Some(k)) => Some((r, colour.as_deref().unwrap_or(k))),
            (Some(_), None) => {
                return Err(crate::ai::runtime::stage(
                    "refine",
                    "the frame was not kept",
                ));
            }
            (None, _) => None,
        };
        let mut planes = Vec::new();
        for (source, answer) in seg.outputs.iter().zip(answers) {
            for p in &source.planes {
                cancel.check("planes")?;
                let ks: Vec<usize> = p.indices.iter().map(|&k| k as usize).collect();
                let part = frame::part_of(&answer, &ks, source.activation, (geo.gw, geo.gh), c);
                let (raw_min, raw_max) = (part.raw_min, part.raw_max);
                let out = if whole {
                    frame::plane_to_frame(
                        part,
                        upsample,
                        guide,
                        refine,
                        c,
                        shown.frame,
                        plane,
                        png,
                        bounds_at,
                        threads,
                    )?
                } else {
                    let (samples, clamped) = frame::plane_samples(
                        part, upsample, guide, refine, c, inner_size, threads,
                    )?;
                    // Into a plane of the frame's aspect, 0 outside.
                    let (pw, ix, iy, iw) = (
                        plane.0 as usize,
                        inner.0 as usize,
                        inner.1 as usize,
                        inner.2 as usize,
                    );
                    let mut full = vec![0f32; pw * plane.1 as usize];
                    for (row, src) in samples.chunks_exact(iw).enumerate() {
                        let at = (iy + row) * pw + ix;
                        full[at..at + iw].copy_from_slice(src);
                    }
                    frame::finish_plane(full, clamped, shown.frame, plane, png, bounds_at, threads)?
                };
                planes.push(SegmentPlane {
                    name: p.name.clone(),
                    tensor: source.tensor.clone(),
                    indices: p.indices.clone(),
                    quantity: source.quantity,
                    png: out.png,
                    coverage: out.coverage,
                    raw_min,
                    raw_max,
                    clamped: out.clamped,
                    bounds: out.bounds,
                });
            }
        }
        cancel.check("planes")?;

        Ok(SegmentReport {
            planes,
            frame_width: shown.frame.0,
            frame_height: shown.frame.1,
            model: loaded.ran,
            model_space: shown.space,
            grid_width: geo.gw,
            grid_height: geo.gh,
            content: c,
            input_clipped: shown.input_clipped,
            input_divisor: shown.input_divisor,
            grey_as_rgb: shown.grey,
            decode_ms: shown.decode_ms,
            model_load_ms: loaded.load_ms,
            session_wait_ms: loaded.wait_ms,
            model_ms,
            planes_ms: planes_started.elapsed().as_millis() as u64,
            plane_width: plane.0,
            plane_height: plane.1,
            shown: bounds_of(rect),
            shown_in_plane: bounds_of(inner),
        })
    }

    fn bounds_of((x, y, width, height): (u32, u32, u32, u32)) -> crate::color::mask::MaskBounds {
        crate::color::mask::MaskBounds {
            x,
            y,
            width,
            height,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ai::grid::geometry;

    fn fit(anchor: LetterboxAnchor) -> SegmentFit {
        SegmentFit::Letterbox {
            fill: Rgb {
                r: 0.0,
                g: 0.0,
                b: 0.0,
            },
            anchor,
        }
    }

    #[test]
    fn the_grid_geometry_is_the_one_stated() {
        let fixed = SegmentSize::Fixed {
            width: 320,
            height: 320,
        };
        assert_eq!(
            geometry(fixed, SegmentFit::Stretch, 6000, 4000).content,
            GridRect {
                x: 0,
                y: 0,
                width: 320,
                height: 320
            }
        );
        // 6000×4000 into 320²: 320×213, centred with the odd row below.
        let g = geometry(fixed, fit(LetterboxAnchor::Centre), 6000, 4000);
        assert_eq!(
            g.content,
            GridRect {
                x: 0,
                y: 53,
                width: 320,
                height: 213
            }
        );
        let g = geometry(fixed, fit(LetterboxAnchor::TopLeft), 4000, 6000);
        assert_eq!(
            g.content,
            GridRect {
                x: 0,
                y: 0,
                width: 213,
                height: 320
            }
        );
        // Longest side 1024, multiples of 32: 1024×683 → grid 1024×704.
        let long = SegmentSize::LongestSide {
            longest: 1024,
            multiple: 32,
        };
        let g = geometry(long, fit(LetterboxAnchor::TopLeft), 6000, 4000);
        assert_eq!((g.gw, g.gh), (1024, 704));
        assert_eq!((g.content.width, g.content.height), (1024, 683));
        let g = geometry(long, SegmentFit::Stretch, 6000, 4000);
        assert_eq!((g.gw, g.gh, g.content.height), (1024, 704, 704));
        // A one-pixel line keeps a pixel.
        let g = geometry(fixed, fit(LetterboxAnchor::Centre), 5000, 1);
        assert_eq!((g.content.width, g.content.height), (320, 1));
    }

    #[test]
    fn a_plane_keeps_the_frames_aspect_at_its_longer_side() {
        let size = |f, l| plane_size(f, Some(l)).unwrap();
        assert_eq!(plane_size((6000, 4000), None).unwrap(), (6000, 4000));
        // The longer side itself is the frame, exactly.
        assert_eq!(size((6000, 4000), 6000), (6000, 4000));
        assert_eq!(size((4000, 6000), 6000), (4000, 6000));
        assert_eq!(size((6000, 4000), 2048), (2048, 1365)); // 1365.33
        assert_eq!(size((4000, 6000), 2048), (1365, 2048));
        // Halves round up: 300 × 101 / 400 = 75.75, 300 × 2 / 400 = 1.5.
        assert_eq!(size((400, 300), 101), (101, 76));
        assert_eq!(size((400, 300), 2), (2, 2));
        // A line keeps a pixel; a square stays square.
        assert_eq!(size((5000, 1), 64), (64, 1));
        assert_eq!(size((512, 512), 100), (100, 100));
        // Every size passes the mask raster's aspect check against its frame.
        for (fw, fh) in [
            (6000u32, 4000u32),
            (4000, 6000),
            (641, 427),
            (5000, 1),
            (7, 3),
        ] {
            for l in 1..=fw.max(fh).min(700) {
                let (pw, ph) = size((fw, fh), l);
                crate::color::mask_run::check_aspect(pw, ph, fw, fh, "m")
                    .unwrap_or_else(|e| panic!("{fw}×{fh} at {l}: {pw}×{ph}: {e:?}"));
            }
        }
        for l in [0, 6001] {
            assert!(matches!(
                plane_size((6000, 4000), Some(l)),
                Err(PixlError::InvalidRequest { field, .. }) if field == "plane_longest"
            ));
        }
    }
}
