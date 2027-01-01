//! Retouching: clone, heal, content-aware fill, AI remove, red eye and pet
//! eye, placed by the caller.
//!
//! `ConvertRequest::retouch` is an ordered list of steps run on the frame
//! straight after the lens correction and before a region's cut, the grade
//! and framing — Lightroom's order: healing is not a look, and the grade,
//! its masks and its keys all see the retouched picture. Each step runs on
//! what the one before it produced. PIXL finds nothing itself: no blemish,
//! no face, no eye; where a step goes and where it copies from are the
//! caller's (`suggest_heal_source` measures a candidate source, and
//! `convert` never calls it).
//!
//! # Geometry
//!
//! Positions are fractions of the frame (`(0, 0)` its top-left corner,
//! `(1, 1)` its bottom-right, the axes scaled independently), and every
//! radius and feather is a fraction of the frame's **shorter side** — so a
//! step means the same place on a preview and on the export, as a mask does.
//! A shape is round **on the frame**: a circle of radius `r` is `r × shorter
//! side` pixels in both directions.
//!
//! A shape becomes pixels through the masks' rasteriser (exact in x, 1/16 in
//! y; see `mask_raster`), as a polygon: a circle or ellipse of `R` pixels is
//! the regular polygon inscribed in it with `max(16, ⌈π / arccos(1 −
//! 1/(64 R))⌉)` vertices (within 1/64 px of the curve), a stroke is the union
//! of the capsules its segments sweep. The feather is the masks' exact
//! three-box feather (`Feather`, radius in the same unit, reaching `3 ×` its
//! pixel radius), so the coverage `w` of a pixel does not depend on the
//! buffer it is computed in.
//!
//! **A refine** (Pass 127b, `refine` on every step: the hole, or the eye
//! steps' pupils, not a pet eye's catchlights) snaps the feathered coverage
//! to the picture's edges with one of [`Refine`]'s methods, reading the
//! picture as the step receives it, in [`Retouch::space`]. With `b` the
//! method's bound (`mask_run::refine_bound`: the guided filter's reach,
//! EdgeSnap's distance and a pixel, matting's band and two, the bilateral
//! solver's `⌈3 σ_s⌉`), the support grows by `b`, and the coverage is made
//! and refined over the shape grown by `4 × feather + 1 + 2b` — a rectangle
//! of the plan's, so every render makes the same plane — and nothing past
//! the support is selected. The methods that read the whole frame on a grade
//! mask read only that rectangle here; the source and a fill's or a remove's
//! context follow the grown support.
//!
//! **The source offset is rounded to whole pixels**, `round(x × width)` and
//! `round(y × height)`, so a clone is the source's samples themselves and no
//! resample softens them. The source lies at the destination moved by the
//! offset, and must lie inside the frame: the spot's support (the shape and
//! its feather's reach, cut to the frame), and for a heal a one-pixel ring
//! around it, moved by the offset. A source that overlaps its destination
//! reads the pixels as the step found them.
//!
//! # Every step
//!
//! `w = coverage × opacity` (red and pet eye have no opacity: their amounts
//! are the strength). A pixel with `w = 0` is not touched. Elsewhere the
//! step computes its result `r` in [`Retouch::space`] and the pixel becomes
//! `in + w (r − in)` there, then back in the working space; at `w = 1` it
//! is `r` itself, with no lerp to round it, and a pixel whose value in the
//! space comes out bit-identical to what went in keeps its original bits (no
//! round trip through the space). Alpha is never touched.
//!
//! - **Clone**: `r(p) = in(p + offset)`. Where `w = 1` the pixel is the
//!   source's working-space value itself, not moved through `space` at all:
//!   `space` is where a soft edge blends.
//! - **Heal**: `r = source + m`, with `m` the membrane of `heal.rs` solved in
//!   `space` over the pixels with `w > 0`, fixed to `destination − source` on
//!   the pixels just outside them. On that ring `r` is the destination, so
//!   the heal has no seam; inside it keeps the source's texture.
//! - **Patch** (Photoshop's Patch tool, Normal mode): the same source texture
//!   and membrane as a heal, over an extended band — `spot.feather` plus the
//!   step's own `feather` — so fitted texture fades into the destination's
//!   surroundings outside the spot itself rather than only inside its edge.
//! - **Move** (Photoshop's Content-Aware Move): the shape's pixels are copied
//!   from the picture as the step found them to the shape displaced by
//!   `offset` (feather-blended at the destination), then the origin is
//!   rebuilt by the content-aware fill over that intermediate picture; the
//!   destination write happens first, so a destination overlapping the
//!   origin is then partly rebuilt with it.
//! - **Fill**: `r` is the hole — every pixel with `w > 0` — rebuilt from
//!   patches of the rest of the frame (`fill.rs`: PatchMatch completion on a
//!   pyramid, in `space`, reproducible for its seed). It reads the whole
//!   frame, so a region with a fill in it decodes the whole frame.
//! - **Remove**: `r` is an inpainting model's answer for the hole, shown a
//!   crop around it (`remove.rs`; the model and everything about how it is
//!   shown are the caller's, as for `segment`). Needs the `enhance`
//!   feature, and a pipeline without highlights above white.
//! - **Red eye**: `red' = red + desaturate × (min(red, (green + blue)/2) −
//!   red)` — only a red excess is removed — then every channel `× (1 −
//!   darken)`. Refused on a single-channel image.
//! - **Pet eye**: every channel `v' = v + amount × (pupil_level − v)`: the
//!   bright eye-shine pulled to a dark neutral the caller names.
//!
//! # Regions
//!
//! A region renders its context rectangle exactly as the whole frame would:
//! the frame is decoded over the rectangle every live step needs — working
//! back from the last step, a step whose support touches what is needed
//! adds everything it reads (its support and its source, with the heal's
//! ring) — and a step whose support never touches it does not run
//! (`RetouchStepReport::ran` is false). A heal solves over its whole spot
//! wherever the region cuts it.

pub(crate) mod fill;
pub(crate) mod heal;
pub(crate) mod remove;
pub mod suggest;

use crate::ai::session::Sessions;
use crate::cancel::Cancel;
use crate::color::grade::{GradeSpace, within};
use crate::color::grade_run::{self, HdrScale, StagePlan};
use crate::color::mask::{Feather, FeatherEdge, FillRule, MaskBounds, Point, Refine};
use crate::color::{mask_raster, mask_run};
use crate::error::PixlError;
use crate::framing::Window;
use crate::graph::RenderCache;

/// The steps, and the space they blend and solve in.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Retouch {
    /// Where a soft edge blends, where a heal's membrane is solved and where
    /// the eye corrections compute — the choice a grade stage makes, with
    /// the same rules: `LinearWorking` is light, an `Encoded` space its code
    /// values (a PQ/HLG one needs an HDR pipeline, as a stage does).
    pub space: GradeSpace,
    /// In order, each on what the one before produced. `1..=1024` of them.
    pub steps: Vec<RetouchStep>,
}

/// One retouching step.
// `Remove` carries a whole model description and is several times the size
// of the others; and a list of steps is a handful of
// values, so it stays unboxed.
#[allow(clippy::large_enum_variant)]
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum RetouchStep {
    /// Copy the source over the spot.
    Clone(Spot),
    /// The source's texture over the spot, its colour fitted to the spot's
    /// surroundings (see the module).
    Heal(Spot),
    /// Photoshop's Patch tool, Normal mode: the destination spot filled with
    /// the source's texture (the spot moved by `spot.source_offset`), its
    /// colour fitted to the destination's surroundings by the heal membrane
    /// exactly as [`RetouchStep::Heal`] fits it.
    ///
    /// How it differs from Heal is destination feathering only, honestly
    /// stated: a heal's membrane is solved over the spot's own feathered
    /// coverage and the result is that texture inside the spot. A patch adds
    /// `feather` (a fraction of the frame's shorter side, `0..=0.5`) to
    /// `spot.feather`'s radius, so the membrane's domain and the blend both
    /// extend that far *outward* into the destination surroundings — pixels
    /// just outside the spot are partly patched texture fading to the
    /// destination, instead of the destination untouched up to a spot-feather
    /// edge. Source fitting is unchanged (the same `heal::solve`, reported as
    /// a heal); there is no second, Photoshop-exact blend-mode maths.
    Patch {
        /// The destination to fill, and where its texture comes from.
        spot: Spot,
        /// The extra blend band past the spot's own feather, a fraction of
        /// the frame's shorter side, `0..=0.5`. Combined with
        /// `spot.feather.radius` it must not exceed `0.5` (refused by this
        /// field). `0` with a hard `spot.feather` is a heal.
        feather: f32,
    },
    /// Photoshop's Content-Aware Move: copy the shape's pixels to the shape
    /// displaced by `offset`, then rebuild the origin.
    ///
    /// Order, and the intermediate buffer it implies: (1) the shape's pixels
    /// are read from the picture as the step found it (a snapshot, so an
    /// overlapping destination never reads its own write) and written,
    /// feather-blended, at the displaced shape; (2) the origin hole is then
    /// rebuilt by the content-aware fill machinery (`fill.rs`, patch 7 px,
    /// 5 rounds a level, seed 1 — the step carries no fill numbers of its
    /// own, so these are stated here rather than chosen per call) reading
    /// the intermediate picture from step (1), moved pixels included. A
    /// destination overlapping the origin is therefore itself partly
    /// rebuilt where the two overlap; place the move clear of itself.
    ///
    /// `offset` is fractions of the frame's width and height, each `-1..=1`,
    /// rounded to whole pixels like a clone's source offset. The destination
    /// — the displaced shape *and its feather's reach* — must lie inside the
    /// frame, refused by `offset`; the origin shape may run off the frame
    /// like a circle spot. `feather` is the sole feather of both the
    /// destination blend and the origin hole, a fraction of the shorter side,
    /// `0..=0.5`, at the frame edge [`FeatherEdge::Extend`]. There is no
    /// opacity or refine on a move.
    Move {
        /// The pixels to move.
        shape: SpotShape,
        /// How far they move, as fractions of the frame's width and height, `-1..=1`.
        offset: Point,
        /// Softens the destination and the origin hole; `0..=0.5` of the shorter side.
        feather: f32,
    },
    /// Rebuild the spot from patches of the rest of the frame.
    Fill(ContentFill),
    /// Fill the spot with an inpainting model's answer.
    Remove(AiRemove),
    /// Take the red out of red pupils.
    RedEye(RedEye),
    /// Pull an animal's eye-shine to a dark neutral.
    PetEye(PetEye),
}

/// Where a clone or heal writes and where it reads.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Spot {
    /// The area written over.
    pub shape: SpotShape,
    /// The source, as the destination moved by this much: `x` a fraction of
    /// the frame's width, `y` of its height, each `-1..=1`, rounded to whole
    /// pixels. The moved spot must lie inside the frame.
    pub source_offset: Point,
    /// Softens the spot's edge; radius as a fraction of the frame's shorter side.
    pub feather: Feather,
    /// Snap the hole's edge to the picture's after the feather (Pass 127b):
    /// any of [`Refine`]'s methods, reading the picture as the step receives
    /// it, in [`Retouch::space`]. It runs over the step's raster rectangle
    /// grown by the method's bound, and nothing farther than that bound past
    /// the feathered shape is selected (see the module). `None` leaves the
    /// coverage as the shape and feather made it.
    pub refine: Option<Refine>,
    /// `0..=1`, multiplying the coverage. 0 changes nothing.
    pub opacity: f32,
}

/// Content-aware fill: the hole the shape covers, rebuilt from the frame
/// (see `fill.rs` for every step of it).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ContentFill {
    /// The hole. Every pixel the shape and its feather reach is rebuilt;
    /// the feather then blends the rebuilt pixels with the original.
    pub shape: SpotShape,
    /// Blends the rebuilt pixels into the original at the hole's edge.
    pub feather: Feather,
    /// Snap the hole's edge to the picture's after the feather (Pass 127b):
    /// any of [`Refine`]'s methods, reading the picture as the step receives
    /// it, in [`Retouch::space`]. It runs over the step's raster rectangle
    /// grown by the method's bound, and nothing farther than that bound past
    /// the feathered shape is selected (see the module). `None` leaves the
    /// coverage as the shape and feather made it.
    pub refine: Option<Refine>,
    /// `0..=1`, multiplying the coverage. 0 changes nothing.
    pub opacity: f32,
    /// Where the patches copied into the hole may come from, in the same
    /// shape geometry as [`ContentFill::shape`] (fractions of the frame, no
    /// feather). `None` is the whole frame, as before. `Some` restricts
    /// patch *candidates* precisely: at every pyramid level, a candidate is
    /// a patch centre whose whole square patch (the `patch × patch` pixels
    /// around it) lies inside this shape — and, as always, inside the frame
    /// and outside the hole. A coarse level's pixel is inside when all its
    /// in-frame children are. The membrane the coarsest level starts from is
    /// unchanged (it is an estimate, not a candidate). If no patch-sized
    /// candidate remains inside the area at some level, the step is refused
    /// by `source_area`.
    pub source_area: Option<SpotShape>,
    /// The side of the square patches compared and copied, in pixels at
    /// every pyramid level: odd, `3..=15`.
    pub patch: u32,
    /// Rounds of search and vote at each level, `1..=50`.
    pub iterations: u32,
    /// The random stream: the same seed on the same frame is the same fill.
    pub seed: u64,
}

/// AI remove: the hole the shape covers, filled by an inpainting model
/// shown a crop around it (see `remove.rs`).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AiRemove {
    /// The hole. The model fills every pixel the shape and its feather
    /// reach; the feather then blends its answer with the original.
    pub shape: SpotShape,
    /// Blends the model's answer into the original at the hole's edge.
    pub feather: Feather,
    /// Snap the hole's edge to the picture's after the feather (Pass 127b):
    /// any of [`Refine`]'s methods, reading the picture as the step receives
    /// it, in [`Retouch::space`]. It runs over the step's raster rectangle
    /// grown by the method's bound, and nothing farther than that bound past
    /// the feathered shape is selected (see the module). `None` leaves the
    /// coverage as the shape and feather made it.
    pub refine: Option<Refine>,
    /// `0..=1`, multiplying the coverage. 0 changes nothing.
    pub opacity: f32,
    /// How much of the surroundings the model sees: the hole's box grown on
    /// every side by this many times its longer side, `0..=4`. With a fixed
    /// grid the crop is then grown to the grid's aspect, and to at least the
    /// grid's size in frame pixels — so a small hole is shown at its own
    /// scale, never enlarged — as far as the frame allows; it is kept inside
    /// the frame. A crop larger than the grid is shown shrunk onto it, and
    /// the answer enlarged back: context costs the fill resolution.
    pub context: f32,
    /// The inpainting model the caller brings.
    pub model: crate::ai::inpaint::InpainterRef,
}

/// The area a spot covers.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum SpotShape {
    /// A disc: `centre` in fractions of the frame (`0..=1` each), `radius`
    /// a fraction of the shorter side, `0 < radius ≤ 0.5`. Round on the
    /// frame; it may run off the frame's edge.
    Circle {
        /// The disc's centre, as fractions of the frame, `0..=1` each.
        centre: Point,
        /// A fraction of the shorter side, `0 < radius ≤ 0.5`.
        radius: f32,
    },
    /// A brush stroke: the union of discs of `radius` swept along the
    /// polyline through `points` (`1..=4096` of them, each `0..=1`; one
    /// point is a disc).
    Stroke {
        /// The path swept, `1..=4096` points as fractions of the frame.
        points: Vec<Point>,
        /// The brush radius, a fraction of the shorter side, `0 < radius ≤ 0.5`.
        radius: f32,
    },
    /// A lasso: the polygon through `points` (fractions of the frame like a
    /// circle's centre, `3..=4096` of them, each `0..=1`), closed from the
    /// last point back to the first and filled under the non-zero rule, as
    /// every spot contour is. Unlike a `Circle` — whose disc may run off
    /// the frame's edge — every vertex of a polygon must lie inside the
    /// frame: a lasso that runs off-frame is refused by
    /// `shape.points[i].x`/`.y`, because the caller drew it there and PIXL
    /// will not silently cut it. (The feather past the outline and a moved
    /// source follow the usual rules for their step.)
    Polygon {
        /// The lasso's corners, `3..=4096` of them, as fractions of the frame.
        points: Vec<Point>,
    },
}

/// An ellipse on the frame.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Ellipse {
    /// Fractions of the frame, `0..=1` each.
    pub centre: Point,
    /// The half-axes before rotation, fractions of the shorter side,
    /// `0 < r ≤ 0.5`.
    pub radius_x: f32,
    /// The second half-axis, before rotation, as `radius_x`.
    pub radius_y: f32,
    /// Degrees, clockwise on screen, `-360..=360`.
    pub rotate_degrees: f32,
}

/// Red eye, on the pupils the caller placed.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RedEye {
    /// `1..=16` of them.
    pub pupils: Vec<Ellipse>,
    /// Softens the pupils' edges; radius as a fraction of the shorter side.
    pub feather: Feather,
    /// Snap the pupils' edge to the picture's after the feather (Pass 127b):
    /// any of [`Refine`]'s methods, reading the picture as the step receives
    /// it, in [`Retouch::space`]. It runs over the step's raster rectangle
    /// grown by the method's bound, and nothing farther than that bound past
    /// the feathered shape is selected (see the module). `None` leaves the
    /// coverage as the shape and feather made it.
    pub refine: Option<Refine>,
    /// `0..=1`: how far red moves to `min(red, (green + blue)/2)`.
    pub desaturate: f32,
    /// `0..=1`: every channel is multiplied by `1 − darken`.
    pub darken: f32,
}

/// Pet eye, on the pupils the caller placed.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PetEye {
    /// `1..=16` of them.
    pub pupils: Vec<Ellipse>,
    /// Softens the pupils' edges; radius as a fraction of the shorter side.
    pub feather: Feather,
    /// Snap the pupils' edge to the picture's after the feather (Pass 127b),
    /// as [`RedEye::refine`]; the catchlights are not refined.
    pub refine: Option<Refine>,
    /// `0..=1`: how far every channel moves to `pupil_level`.
    pub amount: f32,
    /// `0..=1`, the pupil's neutral in `Retouch::space`'s values.
    pub pupil_level: f32,
    /// The catchlights, `0..=32` of them, painted in order after the pupils
    /// are filled; each where the caller put it, on a pupil or not. Empty
    /// paints none.
    pub catchlights: Vec<Catchlight>,
}

/// A catchlight: the small reflection of a light that makes an eye look
/// alive, which filling a pupil paints over. A soft disc of one level,
///
/// ```text
/// v ← v + c × (level − v)        per channel, in Retouch::space
/// ```
///
/// with `c` the disc's coverage after its feather (`level` itself at
/// `c = 1`, the pixel's own bits at `c = 0`). Round on the frame, like a
/// spot.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Catchlight {
    /// Fractions of the frame, `0..=1` each.
    pub centre: Point,
    /// A fraction of the shorter side, `0 < radius ≤ 0.5`.
    pub radius: f32,
    /// The catchlight's neutral in `Retouch::space`'s values: `0..=16`.
    /// Above 1 it is brighter than white, which a pipeline with headroom
    /// keeps and any other clips at its output.
    pub level: f32,
    /// The disc's own soft edge.
    pub feather: Feather,
}

/// What the retouch did.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RetouchReport {
    /// The space the steps ran in.
    pub space: String,
    /// One per step, in order.
    pub steps: Vec<RetouchStepReport>,
}

/// What one step did.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RetouchStepReport {
    /// False for a step that changes nothing as stated (an offset that
    /// rounds to no pixels, opacity or amounts 0) and for one a region's
    /// context did not need.
    pub ran: bool,
    /// Pixels with coverage above 0: the ones the step may have changed.
    pub pixels: u64,
    /// Their bounding rectangle, in frame pixels.
    pub bounds: Option<MaskBounds>,
    /// Present for a heal that ran.
    pub heal: Option<HealReport>,
    /// Present for a fill that ran.
    pub fill: Option<FillReport>,
    /// Present for an AI remove that ran.
    pub remove: Option<RemoveReport>,
    /// The step with its numbers in pixels.
    pub line: String,
}

/// What an AI remove showed its model and what came back.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct RemoveReport {
    /// The model that ran.
    pub model: crate::ai::ModelRan,
    pub model_space: String,
    /// The crop the model was shown, in frame pixels.
    pub crop: MaskBounds,
    pub grid_width: u32,
    pub grid_height: u32,
    /// Where the crop sat on the grid.
    pub content: crate::ai::segment::GridRect,
    /// Grid pixels the mask marked to fill.
    pub hole_grid_pixels: u64,
    /// Samples clipped into `0..=1` on the way in (out-of-gamut colour, a
    /// kernel's ringing).
    pub input_clipped: u64,
    /// Samples of the answer clamped into `0..=1`.
    pub output_clamped: u64,
    /// Building the model's session; 0 on a caller's `ModelSession`.
    pub load_ms: u64,
    /// On a caller's `ModelSession`, how long the step waited for it.
    pub session_wait_ms: Option<u64>,
    pub run_ms: u64,
}

/// How a content-aware fill went.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct FillReport {
    /// Pyramid levels, the frame itself included.
    pub levels: u32,
    /// Pixels rebuilt (coverage above 0).
    pub hole_pixels: u64,
    /// The finest level's last search: the mean over the patches that
    /// overlap the hole of the squared difference per sample between each
    /// and the patch it copies, in the space's values. Lower is a closer
    /// match; a hole in texture the frame has nowhere else reads high.
    pub mean_distance: f32,
}

/// How a heal's membrane was solved.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct HealReport {
    /// Pixels on the ring the membrane is fixed to.
    pub ring_pixels: u64,
    /// Multigrid V-cycles run (0 when the start was already the answer).
    pub cycles: u32,
    /// The largest residual left, as the change one more sweep would make,
    /// in the space's values.
    pub residual: f32,
    /// Whether that is below the tolerance (1e-11), rather than the solve
    /// stopping at its cycle limit (60).
    pub converged: bool,
}

const MAX_STEPS: usize = 1024;
const MAX_STROKE_POINTS: usize = 4096;
const MAX_POLYGON_POINTS: usize = 4096;
const MAX_PUPILS: usize = 16;
const MAX_CATCHLIGHTS: usize = 32;

impl Retouch {
    /// The numbers, before a byte is read. What needs the frame (a source
    /// outside it) or the channels (red eye on grey) is checked at plan.
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        if self.steps.is_empty() || self.steps.len() > MAX_STEPS {
            return Err(PixlError::invalid(
                &format!("{field}.steps"),
                format!("must hold 1–{MAX_STEPS} steps, got {}", self.steps.len()),
            ));
        }
        for (i, step) in self.steps.iter().enumerate() {
            let f = format!("{field}.steps[{i}]");
            match step {
                RetouchStep::Clone(s) | RetouchStep::Heal(s) => s.validate(&f)?,
                RetouchStep::Patch { spot, feather } => {
                    spot.validate(&format!("{f}.spot"))?;
                    within(&format!("{f}.feather"), *feather, 0.0, 0.5)?;
                    if spot.feather.radius + feather > 0.5 {
                        return Err(PixlError::invalid(
                            &format!("{f}.feather"),
                            format!(
                                "the patch feather plus spot.feather.radius is {} of the shorter side, past the 0.5 a feather can reach — make one of them smaller",
                                spot.feather.radius + feather
                            ),
                        ));
                    }
                }
                RetouchStep::Move {
                    shape,
                    offset,
                    feather,
                } => {
                    shape.validate(&format!("{f}.shape"))?;
                    within(&format!("{f}.offset.x"), offset.x, -1.0, 1.0)?;
                    within(&format!("{f}.offset.y"), offset.y, -1.0, 1.0)?;
                    within(&format!("{f}.feather"), *feather, 0.0, 0.5)?;
                }
                RetouchStep::Fill(c) => {
                    c.shape.validate(&format!("{f}.shape"))?;
                    if let Some(area) = &c.source_area {
                        area.validate(&format!("{f}.source_area"))?;
                    }
                    c.feather.validate(&format!("{f}.feather"))?;
                    refine_ok(&c.refine, &f)?;
                    within(&format!("{f}.opacity"), c.opacity, 0.0, 1.0)?;
                    if !(3..=15).contains(&c.patch) || c.patch.is_multiple_of(2) {
                        return Err(PixlError::invalid(
                            &format!("{f}.patch"),
                            format!("must be odd and 3–15 pixels, got {}", c.patch),
                        ));
                    }
                    if !(1..=50).contains(&c.iterations) {
                        return Err(PixlError::invalid(
                            &format!("{f}.iterations"),
                            format!("must be 1–50, got {}", c.iterations),
                        ));
                    }
                }
                RetouchStep::Remove(a) => {
                    a.shape.validate(&format!("{f}.shape"))?;
                    a.feather.validate(&format!("{f}.feather"))?;
                    refine_ok(&a.refine, &f)?;
                    within(&format!("{f}.opacity"), a.opacity, 0.0, 1.0)?;
                    within(&format!("{f}.context"), a.context, 0.0, 4.0)?;
                    a.model.validate(&format!("{f}.model"))?;
                    // No enhance-feature refusal here: a remove whose refine
                    // selects nothing is an identity that loads no model
                    // (E60), in any build. A remove that would run refuses
                    // at the run, after every field has been checked.
                }
                RetouchStep::RedEye(e) => {
                    pupils(&e.pupils, &f)?;
                    e.feather.validate(&format!("{f}.feather"))?;
                    refine_ok(&e.refine, &f)?;
                    within(&format!("{f}.desaturate"), e.desaturate, 0.0, 1.0)?;
                    within(&format!("{f}.darken"), e.darken, 0.0, 1.0)?;
                }
                RetouchStep::PetEye(e) => {
                    pupils(&e.pupils, &f)?;
                    e.feather.validate(&format!("{f}.feather"))?;
                    refine_ok(&e.refine, &f)?;
                    within(&format!("{f}.amount"), e.amount, 0.0, 1.0)?;
                    within(&format!("{f}.pupil_level"), e.pupil_level, 0.0, 1.0)?;
                    if e.catchlights.len() > MAX_CATCHLIGHTS {
                        return Err(PixlError::invalid(
                            &format!("{f}.catchlights"),
                            format!(
                                "at most {MAX_CATCHLIGHTS} catchlights a step, got {}",
                                e.catchlights.len()
                            ),
                        ));
                    }
                    for (k, c) in e.catchlights.iter().enumerate() {
                        let f = format!("{f}.catchlights[{k}]");
                        SpotShape::Circle {
                            centre: c.centre,
                            radius: c.radius,
                        }
                        .validate(&f)?;
                        within(&format!("{f}.level"), c.level, 0.0, 16.0)?;
                        c.feather.validate(&format!("{f}.feather"))?;
                    }
                }
            }
        }
        Ok(())
    }
}

impl Spot {
    fn validate(&self, field: &str) -> Result<(), PixlError> {
        self.shape.validate(&format!("{field}.shape"))?;
        within(
            &format!("{field}.source_offset.x"),
            self.source_offset.x,
            -1.0,
            1.0,
        )?;
        within(
            &format!("{field}.source_offset.y"),
            self.source_offset.y,
            -1.0,
            1.0,
        )?;
        self.feather.validate(&format!("{field}.feather"))?;
        refine_ok(&self.refine, field)?;
        within(&format!("{field}.opacity"), self.opacity, 0.0, 1.0)
    }
}

/// A step's refine, refused by `<field>.refine.<method>.<number>`.
fn refine_ok(refine: &Option<Refine>, field: &str) -> Result<(), PixlError> {
    match refine {
        Some(r) => r.validate(&format!("{field}.refine")),
        None => Ok(()),
    }
}

impl SpotShape {
    pub(crate) fn validate(&self, field: &str) -> Result<(), PixlError> {
        match self {
            SpotShape::Circle { centre, radius } => {
                point(centre, &format!("{field}.centre"))?;
                radius_ok(*radius, &format!("{field}.radius"))
            }
            SpotShape::Stroke { points, radius } => {
                if points.is_empty() || points.len() > MAX_STROKE_POINTS {
                    return Err(PixlError::invalid(
                        &format!("{field}.points"),
                        format!(
                            "a stroke needs 1–{MAX_STROKE_POINTS} points, got {}",
                            points.len()
                        ),
                    ));
                }
                for (i, p) in points.iter().enumerate() {
                    point(p, &format!("{field}.points[{i}]"))?;
                }
                radius_ok(*radius, &format!("{field}.radius"))
            }
            SpotShape::Polygon { points } => {
                if points.len() < 3 || points.len() > MAX_POLYGON_POINTS {
                    return Err(PixlError::invalid(
                        &format!("{field}.points"),
                        format!(
                            "a polygon needs at least 3 and at most {MAX_POLYGON_POINTS} points, got {}",
                            points.len()
                        ),
                    ));
                }
                for (i, p) in points.iter().enumerate() {
                    point(p, &format!("{field}.points[{i}]"))?;
                }
                Ok(())
            }
        }
    }
}

fn point(p: &Point, field: &str) -> Result<(), PixlError> {
    within(&format!("{field}.x"), p.x, 0.0, 1.0)?;
    within(&format!("{field}.y"), p.y, 0.0, 1.0)
}

fn radius_ok(r: f32, field: &str) -> Result<(), PixlError> {
    within(field, r, 0.0, 0.5)?;
    if r <= 0.0 {
        return Err(PixlError::invalid(
            field,
            "must be above 0 (a fraction of the frame's shorter side)",
        ));
    }
    Ok(())
}

fn pupils(list: &[Ellipse], field: &str) -> Result<(), PixlError> {
    if list.is_empty() || list.len() > MAX_PUPILS {
        return Err(PixlError::invalid(
            &format!("{field}.pupils"),
            format!("must hold 1–{MAX_PUPILS} ellipses, got {}", list.len()),
        ));
    }
    for (i, e) in list.iter().enumerate() {
        let f = format!("{field}.pupils[{i}]");
        point(&e.centre, &format!("{f}.centre"))?;
        radius_ok(e.radius_x, &format!("{f}.radius_x"))?;
        radius_ok(e.radius_y, &format!("{f}.radius_y"))?;
        within(
            &format!("{f}.rotate_degrees"),
            e.rotate_degrees,
            -360.0,
            360.0,
        )?;
    }
    Ok(())
}

// ── Plan ─────────────────────────────────────────────────────────────────────

/// What a step does, with its numbers in pixels.
#[derive(Debug, Clone, Copy)]
enum Kind {
    Clone {
        dx: i64,
        dy: i64,
    },
    Heal {
        dx: i64,
        dy: i64,
    },
    Patch {
        dx: i64,
        dy: i64,
    },
    Move {
        dx: i64,
        dy: i64,
    },
    Fill {
        patch: u32,
        iterations: u32,
        seed: u64,
    },
    /// The crop is filled in once the support is known.
    Remove {
        crop: MaskBounds,
    },
    RedEye {
        desaturate: f32,
        darken: f32,
    },
    PetEye {
        amount: f32,
        level: f32,
    },
}

/// One catchlight of a pet-eye step, planned for the frame as the step's own
/// shape is.
struct LightPlan {
    contours: Vec<Vec<(f32, f32)>>,
    feather_px: usize,
    edge: FeatherEdge,
    support: MaskBounds,
    raster: MaskBounds,
    level: f32,
}

/// One step, planned for the frame.
pub(crate) struct StepPlan {
    kind: Kind,
    /// `None` for a step that changes nothing as stated, with why.
    identity: Option<&'static str>,
    /// The hole's (or the pupils') refine, run over `raster` (Pass 127b).
    refine: Option<Refine>,
    /// The shape's outline, in frame pixels.
    contours: Vec<Vec<(f32, f32)>>,
    feather_px: usize,
    edge: FeatherEdge,
    opacity: f32,
    /// Where the coverage can be above 0: the shape and the feather's reach,
    /// and a refine's bound past them, cut to the frame.
    support: MaskBounds,
    /// Where the coverage is computed: far enough past the support that no
    /// window edge changes a sample of it (see [`plan_geometry`]).
    raster: MaskBounds,
    /// Everything the step reads.
    reads: MaskBounds,
    /// Everywhere the step can change a pixel: the support, and a pet eye's
    /// catchlights.
    writes: MaskBounds,
    /// A pet eye's catchlights, in order.
    lights: Vec<LightPlan>,
    /// A move's destination: the origin contours translated by the offset,
    /// and its support (inside the frame, refused by `offset`) and raster
    /// rectangle. Empty/`0×0` for every other step.
    dest_contours: Vec<Vec<(f32, f32)>>,
    dest_support: MaskBounds,
    dest_raster: MaskBounds,
    /// A fill's `source_area` outline in frame pixels; empty for `None` and
    /// for every other step. Rasterised over the whole frame when the fill
    /// runs.
    source_contours: Vec<Vec<(f32, f32)>>,
    /// The inpainter of a `Remove` step.
    model: Option<crate::ai::inpaint::InpainterRef>,
    field: String,
    describe: String,
}

/// The steps planned for the frame: everything that needs its size, and
/// nothing that needs the pixels' space (see [`RetouchGeometry::with_space`]).
pub(crate) struct RetouchGeometry {
    steps: Vec<StepPlan>,
    frame: (u32, u32),
}

/// The steps with the way into their space and back.
pub(crate) struct RetouchPlan {
    geometry: RetouchGeometry,
    space: StagePlan,
    /// Per step: for a `Remove`, the way into its model's space and back.
    models: Vec<Option<ModelMoves>>,
}

/// From the working space into a model's space, and back.
pub(crate) struct ModelMoves {
    pub into: crate::color::cms::SpaceMove,
    pub out: crate::color::cms::SpaceMove,
}

/// A plan, and the part of the frame it runs over.
pub(crate) struct RetouchStage<'a> {
    pub plan: &'a RetouchPlan,
    /// The buffer's rectangle in the frame.
    pub window: Window,
    /// Which steps run: all of them over the whole frame, the ones a
    /// region's context needs over a region.
    pub live: Vec<bool>,
    /// The steps the buffer has had already (a kept picture): not run again.
    pub done: usize,
    /// The step count after which the picture is wanted back, above `done`.
    pub keep: Option<usize>,
}

/// Plan `retouch` for a `width × height` frame of `colour_ch` colour
/// channels: every shape in pixels, every support and source, every refusal
/// that needs the frame. Pure; reads no pixels.
pub(crate) fn plan_geometry(
    retouch: &Retouch,
    field: &str,
    (width, height): (u32, u32),
    colour_ch: u8,
    cap: crate::limits::Cap<'_>,
) -> Result<RetouchGeometry, PixlError> {
    retouch.validate(field)?;
    let (fw, fh) = (width as f64, height as f64);
    let shorter = width.min(height) as f64;
    let frame = MaskBounds {
        x: 0,
        y: 0,
        width,
        height,
    };
    let mut steps = Vec::with_capacity(retouch.steps.len());
    for (i, step) in retouch.steps.iter().enumerate() {
        let f = format!("{field}.steps[{i}]");
        let (contours, feather, opacity, kind, identity, describe) = match step {
            RetouchStep::Clone(s) | RetouchStep::Heal(s) => {
                let dx = (s.source_offset.x as f64 * fw).round() as i64;
                let dy = (s.source_offset.y as f64 * fh).round() as i64;
                let heal = matches!(step, RetouchStep::Heal(_));
                let kind = if heal {
                    Kind::Heal { dx, dy }
                } else {
                    Kind::Clone { dx, dy }
                };
                let identity = if s.opacity == 0.0 {
                    Some("opacity 0")
                } else if dx == 0 && dy == 0 {
                    Some("the source offset rounds to no pixels on this frame")
                } else {
                    None
                };
                let describe = format!(
                    "{} from ({dx:+}, {dy:+}) px, feather {} px, opacity {}",
                    if heal { "heal" } else { "clone" },
                    s.feather.pixels(width, height),
                    s.opacity
                );
                (
                    spot_contours(&s.shape, (fw, fh), shorter),
                    s.feather,
                    s.opacity,
                    kind,
                    identity,
                    describe,
                )
            }
            RetouchStep::Patch { spot: s, feather } => {
                let dx = (s.source_offset.x as f64 * fw).round() as i64;
                let dy = (s.source_offset.y as f64 * fh).round() as i64;
                // The extended blend band: the spot's own feather plus the
                // patch feather past it (validate keeps the sum at `0.5`).
                let feather = Feather {
                    radius: s.feather.radius + feather,
                    edge: s.feather.edge,
                };
                let identity = if s.opacity == 0.0 {
                    Some("opacity 0")
                } else if dx == 0 && dy == 0 {
                    Some("the source offset rounds to no pixels on this frame")
                } else {
                    None
                };
                let describe = format!(
                    "patch from ({dx:+}, {dy:+}) px, feather {} px, opacity {}",
                    feather.pixels(width, height),
                    s.opacity
                );
                (
                    spot_contours(&s.shape, (fw, fh), shorter),
                    feather,
                    s.opacity,
                    Kind::Patch { dx, dy },
                    identity,
                    describe,
                )
            }
            RetouchStep::Move {
                shape,
                offset,
                feather,
            } => {
                let dx = (offset.x as f64 * fw).round() as i64;
                let dy = (offset.y as f64 * fh).round() as i64;
                let feather = Feather {
                    radius: *feather,
                    edge: FeatherEdge::Extend,
                };
                let identity =
                    (dx == 0 && dy == 0).then_some("the offset rounds to no pixels on this frame");
                (
                    spot_contours(shape, (fw, fh), shorter),
                    feather,
                    1.0,
                    Kind::Move { dx, dy },
                    identity,
                    format!(
                        "content-aware move by ({dx:+}, {dy:+}) px, feather {} px",
                        feather.pixels(width, height)
                    ),
                )
            }
            RetouchStep::Fill(c) => (
                spot_contours(&c.shape, (fw, fh), shorter),
                c.feather,
                c.opacity,
                Kind::Fill {
                    patch: c.patch,
                    iterations: c.iterations,
                    seed: c.seed,
                },
                (c.opacity == 0.0).then_some("opacity 0"),
                format!(
                    "content-aware fill: patch {} px, {} round(s) a level, seed {}, feather {} px, opacity {}",
                    c.patch,
                    c.iterations,
                    c.seed,
                    c.feather.pixels(width, height),
                    c.opacity
                ),
            ),
            RetouchStep::Remove(a) => (
                spot_contours(&a.shape, (fw, fh), shorter),
                a.feather,
                a.opacity,
                Kind::Remove {
                    crop: MaskBounds {
                        x: 0,
                        y: 0,
                        width: 0,
                        height: 0,
                    },
                },
                (a.opacity == 0.0).then_some("opacity 0"),
                format!(
                    "ai remove: {}, context {}, feather {} px, opacity {}",
                    a.model.model.name(),
                    a.context,
                    a.feather.pixels(width, height),
                    a.opacity
                ),
            ),
            RetouchStep::RedEye(e) => {
                let identity =
                    (e.desaturate == 0.0 && e.darken == 0.0).then_some("desaturate and darken 0");
                // An identity red eye does nothing, on grey included: the
                // capability refusal is for a step that would act.
                if colour_ch == 1 && identity.is_none() {
                    return Err(PixlError::unsupported(
                        "red eye on a single-channel image",
                        format!(
                            "{f}: red eye removes red's excess over green and blue, and a single-channel image has neither — set pixel.channels to 3, or use PetEye"
                        ),
                    ));
                }
                (
                    ellipse_contours(&e.pupils, (fw, fh), shorter),
                    e.feather,
                    1.0,
                    Kind::RedEye {
                        desaturate: e.desaturate,
                        darken: e.darken,
                    },
                    identity,
                    format!(
                        "red eye: {} pupil(s), feather {} px, desaturate {}, darken {}",
                        e.pupils.len(),
                        e.feather.pixels(width, height),
                        e.desaturate,
                        e.darken
                    ),
                )
            }
            RetouchStep::PetEye(e) => {
                let identity = (e.amount == 0.0 && e.catchlights.is_empty()).then_some("amount 0");
                (
                    ellipse_contours(&e.pupils, (fw, fh), shorter),
                    e.feather,
                    1.0,
                    Kind::PetEye {
                        amount: e.amount,
                        level: e.pupil_level,
                    },
                    identity,
                    format!(
                        "pet eye: {} pupil(s), feather {} px, amount {} toward {}{}",
                        e.pupils.len(),
                        e.feather.pixels(width, height),
                        e.amount,
                        e.pupil_level,
                        if e.catchlights.is_empty() {
                            String::new()
                        } else {
                            format!(", {} catchlight(s)", e.catchlights.len())
                        }
                    ),
                )
            }
        };
        let mut kind = kind;
        let refine = match step {
            RetouchStep::Clone(s) | RetouchStep::Heal(s) => s.refine,
            RetouchStep::Patch { spot: s, .. } => s.refine,
            RetouchStep::Move { .. } => None,
            RetouchStep::Fill(c) => c.refine,
            RetouchStep::Remove(a) => a.refine,
            RetouchStep::RedEye(e) => e.refine,
            RetouchStep::PetEye(e) => e.refine,
        };
        let describe = match &refine {
            Some(r) => format!(
                "{describe}, refine: {}",
                mask_run::describe_refine(r, (width, height))
            ),
            None => describe,
        };
        let feather_px = feather.pixels(width, height);
        let shape = contour_bounds(&contours, (width, height));
        // How far a refine can select past the feathered shape (Pass 127b).
        let bound = refine
            .as_ref()
            .map_or(0, |r| mask_run::refine_bound(r, (width, height)));
        // Three box passes of radius r reach 3r; one more r (and a pixel)
        // of room keeps every window edge's shorter tap count off the
        // samples that can be above 0 (see `mask_raster::feather`). A
        // refine selects at most `bound` farther, and reads `bound` past
        // that: it runs over the raster rectangle, which holds both, and is
        // the same rectangle in every render.
        let support = grow(shape, 3 * feather_px + bound, frame);
        let raster = grow(shape, 4 * feather_px + 1 + 2 * bound, frame);
        // A move's destination, planned as its origin is: the displaced
        // support must lie inside the frame (refused by `offset`, even for
        // an identity move, whose offset rounds to a support already inside).
        let zero = MaskBounds {
            x: 0,
            y: 0,
            width: 0,
            height: 0,
        };
        let (dest_contours, dest_support, dest_raster) = match kind {
            Kind::Move { dx, dy } => {
                let dest_support =
                    shift_named(support, dx, dy, frame, &f, "offset", "the destination")?;
                let dest_contours: Vec<Vec<(f32, f32)>> = contours
                    .iter()
                    .map(|c| {
                        c.iter()
                            .map(|&(x, y)| (x + dx as f32, y + dy as f32))
                            .collect()
                    })
                    .collect();
                let dest_shape = contour_bounds(&dest_contours, (width, height));
                let dest_raster = grow(dest_shape, 4 * feather_px + 1, frame);
                (dest_contours, dest_support, dest_raster)
            }
            _ => (Vec::new(), zero, zero),
        };
        let reads = match kind {
            // The source rect is validated even for an identity step: a
            // stated source outside the frame is an invalid field value
            // whatever the opacity (geometry.md states the refusal
            // without an identity exception).
            Kind::Clone { dx, dy } => {
                let source = shift(support, dx, dy, frame, &f)?;
                if identity.is_some() {
                    support
                } else {
                    union(support, source)
                }
            }
            Kind::Heal { dx, dy } | Kind::Patch { dx, dy } => {
                let ring = grow(support, 1, frame);
                let source = shift(ring, dx, dy, frame, &f)?;
                if identity.is_some() {
                    support
                } else {
                    union(ring, source)
                }
            }
            // The destination was validated above; the origin fill reads
            // the whole frame, like a fill.
            Kind::Move { .. } => {
                if identity.is_some() {
                    support
                } else {
                    frame
                }
            }
            _ if identity.is_some() => support,
            // Sources can lie anywhere in the frame.
            Kind::Fill { .. } => frame,
            Kind::Remove { .. } => {
                let RetouchStep::Remove(a) = step else {
                    return Err(PixlError::grade(
                        "retouch",
                        "a remove step without its model",
                    ));
                };
                let crop = remove_crop(support, a.context, a.model.size, frame);
                // The grid the crop is shown to the model on.
                let geo =
                    crate::ai::grid::geometry(a.model.size, a.model.fit, crop.width, crop.height);
                let size_field = format!("{field}.steps[{i}].model.size");
                cap.at(&size_field)
                    .check(u64::from(geo.gw), u64::from(geo.gh))?;
                kind = Kind::Remove { crop };
                crop
            }
            Kind::RedEye { .. } | Kind::PetEye { .. } => support,
        };
        // A pet eye's catchlights: each a disc with its own feather, planned
        // as the step's shape is.
        let lights: Vec<LightPlan> = match step {
            RetouchStep::PetEye(e) => e
                .catchlights
                .iter()
                .map(|c| {
                    let contours = spot_contours(
                        &SpotShape::Circle {
                            centre: c.centre,
                            radius: c.radius,
                        },
                        (fw, fh),
                        shorter,
                    );
                    let feather_px = c.feather.pixels(width, height);
                    let shape = contour_bounds(&contours, (width, height));
                    LightPlan {
                        contours,
                        feather_px,
                        edge: c.feather.edge,
                        support: grow(shape, 3 * feather_px, frame),
                        raster: grow(shape, 4 * feather_px + 1, frame),
                        level: c.level,
                    }
                })
                .collect(),
            _ => Vec::new(),
        };
        let writes = lights.iter().fold(support, |r, l| union(r, l.support));
        let writes = if matches!(kind, Kind::Move { .. }) {
            union(writes, dest_support)
        } else {
            writes
        };
        let source_contours = match step {
            RetouchStep::Fill(c) => c
                .source_area
                .as_ref()
                .map_or_else(Vec::new, |area| spot_contours(area, (fw, fh), shorter)),
            _ => Vec::new(),
        };
        let reads = union(reads, writes);
        // A refine reads the picture over the whole raster rectangle.
        let reads = if refine.is_some() && identity.is_none() {
            union(reads, raster)
        } else {
            reads
        };
        steps.push(StepPlan {
            kind,
            identity,
            refine,
            contours,
            feather_px,
            edge: feather.edge,
            opacity,
            support,
            raster,
            reads,
            writes,
            lights,
            dest_contours,
            dest_support,
            dest_raster,
            source_contours,
            model: match step {
                RetouchStep::Remove(a) => Some(a.model.clone()),
                _ => None,
            },
            field: f,
            describe,
        });
    }
    Ok(RetouchGeometry {
        steps,
        frame: (width, height),
    })
}

impl RetouchGeometry {
    /// The rectangle of the frame the steps need in order to produce
    /// `wanted` exactly, and which steps must run for it: working back from
    /// the last step, a step whose support touches what is needed runs, and
    /// adds everything it reads.
    pub(crate) fn needs(&self, wanted: MaskBounds) -> (MaskBounds, Vec<bool>) {
        let mut need = wanted;
        let mut live = vec![false; self.steps.len()];
        for (k, step) in self.steps.iter().enumerate().rev() {
            if self.touches(k, need) {
                live[k] = true;
                need = union(need, step.reads);
            }
        }
        (need, live)
    }

    /// Whether step `k` changes anything, and does so inside `within`.
    pub(crate) fn touches(&self, k: usize, within: MaskBounds) -> bool {
        let step = &self.steps[k];
        step.identity.is_none() && intersects(step.writes, within)
    }

    /// Add the space: planned as a grade stage in it would be, with its
    /// refusals under `field.space`; and for every `Remove` step the way into
    /// its model's space and back (sRGB; a source encoding is refused: the
    /// graph's images are linear PixlRGB).
    pub(crate) fn with_space(
        self,
        space: &GradeSpace,
        field: &str,
        grey: bool,
        hdr: Option<HdrScale>,
    ) -> Result<RetouchPlan, PixlError> {
        let space = grade_run::plan_space(space, &format!("{field}.space"), grey, hdr)?;
        let mut models = Vec::with_capacity(self.steps.len());
        for step in &self.steps {
            // An identity step never runs: its model is not planned (no
            // moves, no HDR refusal for a remove that does nothing).
            if step.identity.is_some() {
                models.push(None);
                continue;
            }
            let Some(model) = &step.model else {
                models.push(None);
                continue;
            };
            if hdr.is_some_and(|h| h.has_headroom()) {
                return Err(PixlError::unsupported(
                    "ai remove on an hdr pipeline",
                    format!(
                        "{}: an inpainting model is shown display-referred pixels in 0..=1, and this pipeline carries highlights above white — remove in a conversion of the SDR picture, or tone map first",
                        step.field
                    ),
                ));
            }
            models.push(Some(model_moves(
                model,
                grey,
                &format!("{}.model.model_space", step.field),
            )?));
        }
        Ok(RetouchPlan {
            geometry: self,
            space,
            models,
        })
    }
}

/// The moves into a Remove step's model space and back.
fn model_moves(
    model: &crate::ai::inpaint::InpainterRef,
    grey: bool,
    field: &str,
) -> Result<ModelMoves, PixlError> {
    use crate::color::cms::{self, SpaceMove};
    use crate::color::{ColourSpaceRef, RenderingIntent};
    let (into, out) = match model.model_space {
        crate::ai::ModelSpace::Srgb => {
            let profile = if grey {
                cms::source_profile(
                    &crate::color::resolve(None, None, ColourSpaceRef::Srgb),
                    true,
                )?
            } else {
                cms::profile_for(&ColourSpaceRef::Srgb)?
            };
            let ch = if grey { 1 } else { 3 };
            let intent = RenderingIntent::RelativeColorimetric;
            (
                SpaceMove::into_space(Some(&ColourSpaceRef::Srgb), &profile, ch, intent, true)?,
                SpaceMove::out_of_space(Some(&ColourSpaceRef::Srgb), &profile, ch, intent, true)?,
            )
        }
        // `InpainterRef::validate` refuses it first; this keeps the
        // refusal if that is bypassed.
        crate::ai::ModelSpace::PixlRgb { .. } => {
            return Err(PixlError::invalid(
                field,
                "an inpainter does not take ModelSpace::PixlRgb — state ModelSpace::Srgb",
            ));
        }
    };
    Ok(ModelMoves { into, out })
}

/// The crop a Remove step shows its model: the hole's `support` grown on
/// every side by `context` times its longer side, then — for a fixed grid —
/// to the grid's aspect by growing its shorter axis and to at least the
/// grid's size, moved inside the frame and cut to it.
fn remove_crop(
    support: MaskBounds,
    context: f32,
    size: crate::ai::segment::SegmentSize,
    frame: MaskBounds,
) -> MaskBounds {
    let long = support.width.max(support.height) as f64;
    let pad = (context as f64 * long).ceil() as usize;
    let grown = grow(support, pad, frame);
    let (mut w, mut h) = (grown.width as f64, grown.height as f64);
    if let crate::ai::segment::SegmentSize::Fixed { width, height } = size {
        let aspect = width as f64 / height as f64;
        if w / h < aspect {
            w = (h * aspect).round();
        } else {
            h = (w / aspect).round();
        }
        if w < width as f64 {
            (w, h) = (width as f64, height as f64);
        }
    }
    let fit = |start: u32, len: u32, want: f64, limit: u32| -> (u32, u32) {
        let want = (want as u32).clamp(len, limit);
        let centre = start as f64 + len as f64 / 2.0;
        let lo = (centre - want as f64 / 2.0).round().max(0.0) as u32;
        let lo = lo.min(limit - want);
        (lo, want)
    };
    let (x, width) = fit(grown.x, grown.width, w, frame.width);
    let (y, height) = fit(grown.y, grown.height, h, frame.height);
    MaskBounds {
        x,
        y,
        width,
        height,
    }
}

/// Vertices for a curve of radius `r` pixels: its inscribed regular polygon
/// strays at most 1/64 px from it.
fn vertices(r: f64) -> usize {
    if r <= 1.0 / 128.0 {
        return 16;
    }
    let step = (1.0 - 1.0 / (64.0 * r)).acos();
    ((std::f64::consts::PI / step).ceil() as usize).clamp(16, 1 << 16)
}

/// A shape's outline in frame pixels. Every contour runs the same way round
/// (angles increasing), so under the non-zero rule their union is inside.
fn spot_contours(shape: &SpotShape, (fw, fh): (f64, f64), shorter: f64) -> Vec<Vec<(f32, f32)>> {
    let px = |p: &Point| (p.x as f64 * fw, p.y as f64 * fh);
    match shape {
        SpotShape::Circle { centre, radius } => {
            vec![disc(px(centre), *radius as f64 * shorter)]
        }
        SpotShape::Stroke { points, radius } => {
            let r = *radius as f64 * shorter;
            let pts: Vec<(f64, f64)> = points.iter().map(px).collect();
            let mut out: Vec<Vec<(f32, f32)>> = pts
                .windows(2)
                .filter(|s| s[0] != s[1])
                .map(|s| capsule(s[0], s[1], r))
                .collect();
            if out.is_empty() {
                out.push(disc(pts[0], r));
            }
            out
        }
        // A lasso is its outline as given, in frame pixels; the masks'
        // rasteriser fills it (non-zero) exactly as it fills a disc's
        // inscribed polygon.
        SpotShape::Polygon { points } => vec![
            points
                .iter()
                .map(|p| {
                    let (x, y) = px(p);
                    (x as f32, y as f32)
                })
                .collect(),
        ],
    }
}

fn disc((cx, cy): (f64, f64), r: f64) -> Vec<(f32, f32)> {
    let n = vertices(r);
    (0..n)
        .map(|k| {
            let t = std::f64::consts::TAU * k as f64 / n as f64;
            ((cx + r * t.cos()) as f32, (cy + r * t.sin()) as f32)
        })
        .collect()
}

/// The area a disc of radius `r` sweeps from `a` to `b`: the half-disc
/// around `b` from `−n` through the direction of travel to `n`, then the
/// half-disc around `a` from `n` back round to `−n` — angles increasing, as
/// [`disc`]'s do.
fn capsule(a: (f64, f64), b: (f64, f64), r: f64) -> Vec<(f32, f32)> {
    let heading = (b.1 - a.1).atan2(b.0 - a.0);
    let half = vertices(r).div_ceil(2);
    let arc = |c: (f64, f64), from: f64, out: &mut Vec<(f32, f32)>| {
        for k in 0..=half {
            let t = from + std::f64::consts::PI * k as f64 / half as f64;
            out.push(((c.0 + r * t.cos()) as f32, (c.1 + r * t.sin()) as f32));
        }
    };
    let mut out = Vec::with_capacity(2 * half + 2);
    arc(b, heading - std::f64::consts::FRAC_PI_2, &mut out);
    arc(a, heading + std::f64::consts::FRAC_PI_2, &mut out);
    out
}

/// Ellipses in frame pixels, each its own contour, angles increasing.
fn ellipse_contours(list: &[Ellipse], (fw, fh): (f64, f64), shorter: f64) -> Vec<Vec<(f32, f32)>> {
    list.iter()
        .map(|e| {
            let (cx, cy) = (e.centre.x as f64 * fw, e.centre.y as f64 * fh);
            let (rx, ry) = (e.radius_x as f64 * shorter, e.radius_y as f64 * shorter);
            let (s, c) = (e.rotate_degrees as f64).to_radians().sin_cos();
            let n = vertices(rx.max(ry));
            (0..n)
                .map(|k| {
                    let t = std::f64::consts::TAU * k as f64 / n as f64;
                    let (x, y) = (rx * t.cos(), ry * t.sin());
                    ((cx + x * c - y * s) as f32, (cy + x * s + y * c) as f32)
                })
                .collect()
        })
        .collect()
}

/// The pixels an outline can touch, cut to the frame.
fn contour_bounds(contours: &[Vec<(f32, f32)>], (w, h): (u32, u32)) -> MaskBounds {
    let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
    for &(x, y) in contours.iter().flatten() {
        x0 = x0.min(x);
        y0 = y0.min(y);
        x1 = x1.max(x);
        y1 = y1.max(y);
    }
    let lo = |v: f32, max: u32| (v.floor().max(0.0) as u32).min(max);
    let hi = |v: f32, max: u32| (v.ceil().max(0.0) as u32).min(max);
    let (ax, ay, bx, by) = (lo(x0, w), lo(y0, h), hi(x1, w), hi(y1, h));
    MaskBounds {
        x: ax,
        y: ay,
        width: bx.saturating_sub(ax),
        height: by.saturating_sub(ay),
    }
}

fn grow(r: MaskBounds, by: usize, frame: MaskBounds) -> MaskBounds {
    let by = by.min(u32::MAX as usize) as u32;
    let x0 = r.x.saturating_sub(by);
    let y0 = r.y.saturating_sub(by);
    let x1 = (r.x + r.width).saturating_add(by).min(frame.width);
    let y1 = (r.y + r.height).saturating_add(by).min(frame.height);
    MaskBounds {
        x: x0,
        y: y0,
        width: x1.saturating_sub(x0),
        height: y1.saturating_sub(y0),
    }
}

/// `r` moved by `(dx, dy)`, which must stay inside the frame.
fn shift(
    r: MaskBounds,
    dx: i64,
    dy: i64,
    frame: MaskBounds,
    field: &str,
) -> Result<MaskBounds, PixlError> {
    shift_named(r, dx, dy, frame, field, "source_offset", "the source")
}

/// [`shift`] refused by `<field>.<name>` and worded for what moved.
fn shift_named(
    r: MaskBounds,
    dx: i64,
    dy: i64,
    frame: MaskBounds,
    field: &str,
    name: &str,
    what: &str,
) -> Result<MaskBounds, PixlError> {
    let (x0, y0) = (r.x as i64 + dx, r.y as i64 + dy);
    let (x1, y1) = (x0 + r.width as i64, y0 + r.height as i64);
    if x0 < 0 || y0 < 0 || x1 > frame.width as i64 || y1 > frame.height as i64 {
        return Err(PixlError::invalid(
            &format!("{field}.{name}"),
            format!(
                "{what} — pixels {}..{} × {}..{} moved by ({dx:+}, {dy:+}) px — reaches outside the {}x{} frame; move it inside",
                r.x,
                r.x + r.width,
                r.y,
                r.y + r.height,
                frame.width,
                frame.height
            ),
        ));
    }
    Ok(MaskBounds {
        x: x0 as u32,
        y: y0 as u32,
        width: r.width,
        height: r.height,
    })
}

fn intersects(a: MaskBounds, b: MaskBounds) -> bool {
    a.width > 0
        && a.height > 0
        && b.width > 0
        && b.height > 0
        && a.x < b.x + b.width
        && b.x < a.x + a.width
        && a.y < b.y + b.height
        && b.y < a.y + a.height
}

fn union(a: MaskBounds, b: MaskBounds) -> MaskBounds {
    if a.width == 0 || a.height == 0 {
        return b;
    }
    if b.width == 0 || b.height == 0 {
        return a;
    }
    let (x0, y0) = (a.x.min(b.x), a.y.min(b.y));
    let x1 = (a.x + a.width).max(b.x + b.width);
    let y1 = (a.y + a.height).max(b.y + b.height);
    MaskBounds {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    }
}

// ── Run ──────────────────────────────────────────────────────────────────────

impl StepPlan {
    /// The line of a step that does not run; `None` for one that does.
    fn idle(&self, done: bool, live: bool) -> Option<String> {
        match (self.identity, done, live) {
            (Some(why), _, _) => Some(format!("{}: {why}, not run", self.describe)),
            (None, true, _) => Some(format!(
                "{}: in the picture the cache kept, not run",
                self.describe
            )),
            (None, false, false) => Some(format!(
                "{}: outside what the region's context needs, not run",
                self.describe
            )),
            (None, false, true) => None,
        }
    }
}

/// What a step is on the device.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) enum DeviceStep {
    /// Not run: its line.
    Idle(String),
    /// Each pixel blended toward what `toward` makes of the picture.
    Blend(DeviceBlend),
    /// [`RetouchPlan::step`] over `reads`, changing `writes`: the serial
    /// steps (a membrane's solve, a patch search, a model), a refine, and
    /// what only Little CMS moves.
    Host {
        reads: MaskBounds,
        writes: MaskBounds,
    },
}

/// `in + w (r − in)` over `over`, a weight a pixel.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) struct DeviceBlend {
    pub over: MaskBounds,
    pub weights: Vec<f32>,
    pub toward: Toward,
    pub line: String,
}

/// A blend's `r`.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) enum Toward {
    /// The pixel `(dx, dy)` away, as the step found it.
    Offset { dx: i64, dy: i64 },
    /// The pixel's red held to its green and blue, then darkened.
    RedEye { desaturate: f32, darken: f32 },
    /// A level a pixel, every channel alike.
    Levels(Vec<f32>),
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
impl RetouchPlan {
    pub(crate) fn space(&self) -> &StagePlan {
        &self.space
    }

    /// The steps as the device runs them, `live` as
    /// [`RetouchGeometry::needs`] says, after the `done` the picture has had;
    /// a picture of `ch` channels.
    pub(crate) fn on_device(
        &self,
        live: &[bool],
        done: usize,
        ch: u8,
        threads: usize,
    ) -> Vec<DeviceStep> {
        let moves = ch == 3 && self.space.device_moves().is_some();
        self.geometry
            .steps
            .iter()
            .zip(live)
            .enumerate()
            .map(|(k, (step, &live))| match step.idle(k < done, live) {
                Some(line) => DeviceStep::Idle(line),
                None => step
                    .blend(self.geometry.frame, threads)
                    .filter(|_| moves && step.refine.is_none())
                    .map_or(
                        DeviceStep::Host {
                            reads: step.reads,
                            writes: step.writes,
                        },
                        DeviceStep::Blend,
                    ),
            })
            .collect()
    }

    /// Live step `k` over `buf`, which covers `window` of the frame.
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn step(
        &self,
        k: usize,
        buf: &mut [f32],
        ch: usize,
        window: MaskBounds,
        threads: usize,
        cancel: Cancel,
        sessions: Sessions,
        cache: Option<&RenderCache>,
    ) -> Result<RetouchStepReport, PixlError> {
        let step = self
            .geometry
            .steps
            .get(k)
            .ok_or_else(|| PixlError::invariant("retouch", "a step the plan does not hold"))?;
        let window = Window {
            frame_width: self.geometry.frame.0,
            frame_height: self.geometry.frame.1,
            x: window.x,
            y: window.y,
            width: window.width,
            height: window.height,
        };
        let moves = self.models.get(k).and_then(Option::as_ref);
        run_step(
            buf, ch, &window, self, step, moves, threads, cancel, sessions, cache,
        )
    }
}

#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
impl StepPlan {
    /// The step as a blend; `None` for the serial ones.
    fn blend(&self, frame: (u32, u32), threads: usize) -> Option<DeviceBlend> {
        let toward = match self.kind {
            Kind::Clone { dx, dy } => Toward::Offset { dx, dy },
            Kind::RedEye { desaturate, darken } => Toward::RedEye { desaturate, darken },
            Kind::PetEye { .. } => Toward::Levels(Vec::new()),
            Kind::Heal { .. }
            | Kind::Patch { .. }
            | Kind::Move { .. }
            | Kind::Fill { .. }
            | Kind::Remove { .. } => return None,
        };
        // A shape's coverage at a pixel of the frame, 0 past its support.
        let shape = |contours: &[Vec<(f32, f32)>], px, edge, support: MaskBounds, r: MaskBounds| {
            let plane = coverage_of(contours, px, edge, r, frame, threads);
            move |x: u32, y: u32| {
                let one = MaskBounds {
                    x,
                    y,
                    width: 1,
                    height: 1,
                };
                match intersects(support, one) {
                    true => plane[((y - r.y) * r.width + (x - r.x)) as usize],
                    false => 0.0,
                }
            }
        };
        let own = shape(
            &self.contours,
            self.feather_px,
            self.edge,
            self.support,
            self.raster,
        );
        let lights: Vec<_> = self
            .lights
            .iter()
            .map(|l| {
                (
                    shape(&l.contours, l.feather_px, l.edge, l.support, l.raster),
                    l.level,
                )
            })
            .collect();
        let over = self.writes;
        let at = (over.y..over.y + over.height)
            .flat_map(|y| (over.x..over.x + over.width).map(move |x| (x, y)));
        let mut pixels = 0u64;
        let (weights, levels): (Vec<f32>, Vec<f32>) = at
            .map(|(x, y)| {
                let w = own(x, y) * self.opacity;
                let Kind::PetEye { amount, level } = self.kind else {
                    pixels += u64::from(w > 0.0);
                    return (w, 0.0);
                };
                // The pupil's fill, then each light over it, as one blend.
                let mut covered = w > 0.0;
                let (mut kept, mut added) = (1.0, 0.0);
                let fills = std::iter::once((w.min(1.0) * amount, w > 0.0, level)).chain(
                    lights.iter().map(|(plane, level)| {
                        let c = plane(x, y);
                        (c.min(1.0), c > 0.0, *level)
                    }),
                );
                for (t, on, level) in fills.filter(|f| f.1) {
                    covered |= on;
                    kept *= 1.0 - t;
                    added = added * (1.0 - t) + t * level;
                }
                pixels += u64::from(covered);
                let w = 1.0 - kept;
                (w, if w > 0.0 { added / w } else { 0.0 })
            })
            .unzip();
        Some(DeviceBlend {
            over,
            weights,
            toward: match toward {
                Toward::Levels(_) => Toward::Levels(levels),
                plain => plain,
            },
            line: format!("{}: {pixels} px", self.describe),
        })
    }
}

/// Run every live step over `buf` (`ch` colour channels per pixel, the
/// working space, covering `stage.window` of the frame). Also returns the
/// buffer as it stood after `stage.keep` steps.
pub(crate) fn run(
    buf: &mut [f32],
    ch: usize,
    stage: &RetouchStage,
    threads: usize,
    cancel: Cancel,
    sessions: Sessions,
    cache: Option<&RenderCache>,
) -> Result<(RetouchReport, Option<Vec<f32>>), PixlError> {
    let plan = stage.plan;
    let mut kept = None;
    let mut steps = Vec::with_capacity(plan.geometry.steps.len());
    for (k, (step, &live)) in plan.geometry.steps.iter().zip(&stage.live).enumerate() {
        cancel.check("retouch")?;
        steps.push(match step.idle(k < stage.done, live) {
            Some(line) => RetouchStepReport {
                ran: false,
                pixels: 0,
                bounds: None,
                heal: None,
                fill: None,
                remove: None,
                line,
            },
            None => run_step(
                buf,
                ch,
                &stage.window,
                plan,
                step,
                plan.models.get(k).and_then(Option::as_ref),
                threads,
                cancel,
                sessions,
                cache,
            )?,
        });
        if stage.keep == Some(k + 1) {
            kept = Some(buf.to_vec());
        }
    }
    cancel.check("retouch")?;
    let report = RetouchReport {
        space: plan.space.space.name(),
        steps,
    };
    Ok((report, kept))
}

/// The step's coverage over its raster rectangle: shape, feather, opacity.
fn coverage(
    step: &StepPlan,
    frame: (u32, u32),
    picture: Picture,
    threads: usize,
) -> Result<Vec<f32>, PixlError> {
    let mut plane = coverage_of(
        &step.contours,
        step.feather_px,
        step.edge,
        step.raster,
        frame,
        threads,
    );
    if let Some(r) = &step.refine {
        refine_coverage(&mut plane, step, frame, r, picture, threads)?;
    }
    if step.opacity != 1.0 {
        for v in &mut plane {
            *v *= step.opacity;
        }
    }
    Ok(plane)
}

/// The picture as a step receives it, for its refine to read: the buffer,
/// its colour channels, where it sits in the frame, and the step's space.
#[derive(Clone, Copy)]
struct Picture<'a> {
    buf: &'a [f32],
    ch: usize,
    window: &'a Window,
    space: &'a StagePlan,
}

/// A step's refine on its coverage (Pass 127b): the picture over the raster
/// rectangle, moved into [`Retouch::space`], as interleaved RGB (a grey
/// picture's sample three times, its luminance the sample itself); the
/// method over that rectangle; then nothing selected past the support. The
/// rectangle is the plan's, so every render computes the same plane.
fn refine_coverage(
    plane: &mut [f32],
    step: &StepPlan,
    frame: (u32, u32),
    r: &Refine,
    p: Picture,
    threads: usize,
) -> Result<(), PixlError> {
    let rr = step.raster;
    let (w, h) = (rr.width as usize, rr.height as usize);
    let mut px = Vec::with_capacity(w * h * p.ch);
    for y in rr.y..rr.y + rr.height {
        let start = ((y - p.window.y) as usize * p.window.width as usize
            + (rr.x - p.window.x) as usize)
            * p.ch;
        px.extend_from_slice(&p.buf[start..start + w * p.ch]);
    }
    grade_run::enter_stage(p.space, &mut px, p.ch as u8, threads)?;
    let (colour, luma): (Vec<f32>, [f32; 3]) = if p.ch == 1 {
        (px.iter().flat_map(|&v| [v; 3]).collect(), [1.0, 0.0, 0.0])
    } else {
        (
            px.chunks_exact(p.ch)
                .flat_map(|q| [q[0], q[1], q[2]])
                .collect(),
            p.space.luma,
        )
    };
    mask_run::refine_plane(
        plane,
        &colour,
        luma,
        (w, h),
        (rr.x as usize, rr.y as usize),
        frame,
        r,
        threads,
    );
    let s = step.support;
    for (j, row) in plane.chunks_exact_mut(w).enumerate() {
        let y = rr.y + j as u32;
        let inside_y = y >= s.y && y < s.y + s.height;
        for (i, v) in row.iter_mut().enumerate() {
            let x = rr.x + i as u32;
            if !(inside_y && x >= s.x && x < s.x + s.width) {
                *v = 0.0;
            }
        }
    }
    Ok(())
}

/// A shape's coverage over `r`, its raster rectangle: the fill, then the
/// feather.
fn coverage_of(
    contours: &[Vec<(f32, f32)>],
    feather_px: usize,
    edge: FeatherEdge,
    r: MaskBounds,
    frame: (u32, u32),
    threads: usize,
) -> Vec<f32> {
    let window = Window {
        frame_width: frame.0,
        frame_height: frame.1,
        x: r.x,
        y: r.y,
        width: r.width,
        height: r.height,
    };
    let (w, h) = (r.width as usize, r.height as usize);
    let mut plane = vec![0f32; w * h];
    mask_raster::rasterise_pixels(contours, FillRule::NonZero, &window, &mut plane, threads);
    mask_raster::feather(
        &mut plane,
        w,
        h,
        feather_px,
        mask_raster::Edges::of(&window, edge),
        threads,
    );
    plane
}

#[expect(clippy::too_many_arguments)]
fn run_step(
    buf: &mut [f32],
    ch: usize,
    window: &Window,
    plan: &RetouchPlan,
    step: &StepPlan,
    moves: Option<&ModelMoves>,
    threads: usize,
    cancel: Cancel,
    sessions: Sessions,
    cache: Option<&RenderCache>,
) -> Result<RetouchStepReport, PixlError> {
    let frame = plan.geometry.frame;
    let plane = coverage(
        step,
        frame,
        Picture {
            buf,
            ch,
            window,
            space: &plan.space,
        },
        threads,
    )?;
    let r = step.raster;
    let at_plane = |x: u32, y: u32| plane[((y - r.y) * r.width + (x - r.x)) as usize];
    // Buffer offset of a frame pixel. Every pixel a live step touches or
    // reads is inside the window, by `needs`.
    let at_buf = |x: i64, y: i64| -> usize {
        ((y as usize - window.y as usize) * window.width as usize
            + (x as usize - window.x as usize))
            * ch
    };
    let s = step.support;
    // The pixels with coverage above 0, in scan order.
    let mut cells: Vec<(u32, u32, f32)> = Vec::new();
    for y in s.y..s.y + s.height {
        for x in s.x..s.x + s.width {
            let w = at_plane(x, y);
            if w > 0.0 {
                cells.push((x, y, w));
            }
        }
    }
    let covered = |cells: &[(u32, u32, f32)]| {
        let b = cells
            .iter()
            .fold(None, |b: Option<(u32, u32, u32, u32)>, &(x, y, _)| {
                Some(match b {
                    None => (x, y, x, y),
                    Some((x0, y0, x1, y1)) => (x0.min(x), y0.min(y), x1.max(x), y1.max(y)),
                })
            });
        b.map(|(x0, y0, x1, y1)| MaskBounds {
            x: x0,
            y: y0,
            width: x1 - x0 + 1,
            height: y1 - y0 + 1,
        })
    };
    let mut bounds = covered(&cells);
    let mut pixels = cells.len() as u64;
    let space = &plan.space;
    let chu = ch as u8;
    let mut heal_report = None;
    let mut fill_report = None;
    let mut remove_report: Option<RemoveReport> = None;

    match step.kind {
        // A heal whose refine selected nothing (E60): EdgeSnap where the
        // shape's core is narrower than twice the distance, Matting where no
        // known pixel lies inside. Nothing is left to heal, so the step is an
        // identity (item 15: no sample is touched) reported with 0 pixels;
        // the membrane is never asked to fit an empty spot, and nothing else
        // (a plain heal, a narrower snap) is run in its place. A heal with
        // no refine and nothing covered keeps the refusal by
        // `retouch.steps[i]` below: there the shape itself is at fault.
        Kind::Heal { .. } | Kind::Patch { .. } if cells.is_empty() && step.refine.is_some() => {}
        // The same E60 identity for a remove: a refine that selected
        // nothing leaves nothing to inpaint, so the model is not even
        // loaded (a bogus model path cannot fail a no-op) and the step
        // reports as the heal above does.
        Kind::Remove { .. } if cells.is_empty() && step.refine.is_some() => {}
        Kind::Clone { dx, dy } => {
            // The source as the step found it, before any of it is written.
            let source: Vec<f32> = cells
                .iter()
                .flat_map(|&(x, y, _)| {
                    let i = at_buf(x as i64 + dx, y as i64 + dy);
                    &buf[i..i + ch]
                })
                .copied()
                .collect();
            let soft: Vec<usize> = (0..cells.len()).filter(|&k| cells[k].2 < 1.0).collect();
            let mut dest_s: Vec<f32> = soft
                .iter()
                .flat_map(|&k| {
                    let i = at_buf(cells[k].0 as i64, cells[k].1 as i64);
                    &buf[i..i + ch]
                })
                .copied()
                .collect();
            let mut src_s: Vec<f32> = soft
                .iter()
                .flat_map(|&k| &source[k * ch..(k + 1) * ch])
                .copied()
                .collect();
            grade_run::enter_stage(space, &mut dest_s, chu, threads)?;
            grade_run::enter_stage(space, &mut src_s, chu, threads)?;
            let weights: Vec<f32> = soft.iter().map(|&k| cells[k].2).collect();
            let (out, changed) = blend(&dest_s, &src_s, &weights, ch);
            // Full coverage: the source's own samples.
            for (k, &(x, y, w)) in cells.iter().enumerate() {
                if w >= 1.0 {
                    let i = at_buf(x as i64, y as i64);
                    buf[i..i + ch].copy_from_slice(&source[k * ch..(k + 1) * ch]);
                }
            }
            write_back(buf, space, out, &changed, chu, threads, |j| {
                let (x, y, _) = cells[soft[j]];
                at_buf(x as i64, y as i64)
            })?;
        }
        // Heal and Patch share this arm whole: the same membrane over the
        // same source. A patch's wider feather is already in the plan's
        // coverage (cells, support, ring), which is the only difference.
        Kind::Heal { dx, dy } | Kind::Patch { dx, dy } => {
            let fr = MaskBounds {
                x: 0,
                y: 0,
                width: frame.0,
                height: frame.1,
            };
            let b = grow(s, 1, fr);
            let (bw, bh) = (b.width as usize, b.height as usize);
            let inside = |x: u32, y: u32| {
                x >= s.x
                    && x < s.x + s.width
                    && y >= s.y
                    && y < s.y + s.height
                    && at_plane(x, y) > 0.0
            };
            let mut kind = vec![heal::ABSENT; bw * bh];
            for (j, row) in kind.chunks_exact_mut(bw).enumerate() {
                let y = b.y + j as u32;
                for (i, k) in row.iter_mut().enumerate() {
                    if inside(b.x + i as u32, y) {
                        *k = heal::UNKNOWN;
                    }
                }
            }
            for j in 0..bh {
                for i in 0..bw {
                    let k = j * bw + i;
                    let near = || {
                        (i > 0 && kind[k - 1] == heal::UNKNOWN)
                            || (i + 1 < bw && kind[k + 1] == heal::UNKNOWN)
                            || (j > 0 && kind[k - bw] == heal::UNKNOWN)
                            || (j + 1 < bh && kind[k + bw] == heal::UNKNOWN)
                    };
                    if kind[k] != heal::UNKNOWN && near() {
                        kind[k] = heal::FIXED;
                    }
                }
            }
            // The spot and its ring, in the box's scan order: where each
            // pixel is in the frame, its destination and source in the space.
            let used: Vec<(u32, u32, u8)> = kind
                .iter()
                .enumerate()
                .filter(|&(_, &kd)| kd != heal::ABSENT)
                .map(|(k, &kd)| (b.x + (k % bw) as u32, b.y + (k / bw) as u32, kd))
                .collect();
            let mut dest_s = Vec::with_capacity(used.len() * ch);
            let mut src_s = Vec::with_capacity(used.len() * ch);
            for &(x, y, _) in &used {
                let (x, y) = (x as i64, y as i64);
                let (d, s) = (at_buf(x, y), at_buf(x + dx, y + dy));
                dest_s.extend_from_slice(&buf[d..d + ch]);
                src_s.extend_from_slice(&buf[s..s + ch]);
            }
            grade_run::enter_stage(space, &mut dest_s, chu, threads)?;
            grade_run::enter_stage(space, &mut src_s, chu, threads)?;
            let mut ring = Vec::new();
            for (j, _) in used.iter().enumerate().filter(|(_, u)| u.2 == heal::FIXED) {
                for c in 0..ch {
                    ring.push(dest_s[j * ch + c] as f64 - src_s[j * ch + c] as f64);
                }
            }
            if ring.is_empty() {
                return Err(PixlError::invalid(
                    &step.field,
                    "the spot covers the whole frame, so no pixel outside it is left to fit its colour to — make the spot smaller",
                ));
            }
            let edges = [
                b.x == 0,
                b.x + b.width == frame.0,
                b.y == 0,
                b.y + b.height == frame.1,
            ];
            let solved = heal::solve(&kind, (bw, bh), edges, ch, &ring, threads, cancel, cache)?;
            // The healed values, the lerp, and the pixels that moved. The
            // unknowns' destinations are packed to the front of `dest_s`.
            let unknowns = solved.m.len() / ch;
            let mut healed = Vec::with_capacity(solved.m.len());
            let mut weights = Vec::with_capacity(unknowns);
            let mut at = Vec::with_capacity(unknowns);
            for (j, &(x, y, kd)) in used.iter().enumerate() {
                if kd != heal::UNKNOWN {
                    continue;
                }
                let n = at.len();
                for c in 0..ch {
                    healed.push((src_s[j * ch + c] as f64 + solved.m[n * ch + c]) as f32);
                }
                dest_s.copy_within(j * ch..(j + 1) * ch, n * ch);
                weights.push(at_plane(x, y));
                at.push(at_buf(x as i64, y as i64));
            }
            let (out, changed) = blend(&dest_s[..at.len() * ch], &healed, &weights, ch);
            write_back(buf, space, out, &changed, chu, threads, |n| at[n])?;
            heal_report = Some(HealReport {
                ring_pixels: (ring.len() / ch) as u64,
                cycles: solved.cycles,
                residual: solved.residual as f32,
                converged: solved.converged,
            });
        }
        Kind::Move { dx, dy } => {
            // The origin fill reads the whole frame (`needs` gives it), so a
            // live move always has it, as a fill does.
            if (window.x, window.y, window.width, window.height) != (0, 0, frame.0, frame.1) {
                return Err(PixlError::grade(
                    "retouch",
                    "a content-aware move ran over part of the frame",
                ));
            }
            // (1) The destination copy, from the picture as found: a
            // snapshot, so an overlapping destination never reads its own
            // write. The blend is a clone's, over the displaced shape.
            let snapshot = buf.to_vec();
            let dest_plane = coverage_of(
                &step.dest_contours,
                step.feather_px,
                step.edge,
                step.dest_raster,
                frame,
                threads,
            );
            let (ds, dr) = (step.dest_support, step.dest_raster);
            let mut dest_cells: Vec<(u32, u32, f32)> = Vec::new();
            for y in ds.y..ds.y + ds.height {
                for x in ds.x..ds.x + ds.width {
                    let w = dest_plane[((y - dr.y) * dr.width + (x - dr.x)) as usize];
                    if w > 0.0 {
                        dest_cells.push((x, y, w));
                    }
                }
            }
            let source: Vec<f32> = dest_cells
                .iter()
                .flat_map(|&(x, y, _)| {
                    let i = at_buf(x as i64 - dx, y as i64 - dy);
                    &snapshot[i..i + ch]
                })
                .copied()
                .collect();
            let soft: Vec<usize> = (0..dest_cells.len())
                .filter(|&k| dest_cells[k].2 < 1.0)
                .collect();
            let mut dest_s: Vec<f32> = soft
                .iter()
                .flat_map(|&k| {
                    let i = at_buf(dest_cells[k].0 as i64, dest_cells[k].1 as i64);
                    &snapshot[i..i + ch]
                })
                .copied()
                .collect();
            let mut src_s: Vec<f32> = soft
                .iter()
                .flat_map(|&k| &source[k * ch..(k + 1) * ch])
                .copied()
                .collect();
            grade_run::enter_stage(space, &mut dest_s, chu, threads)?;
            grade_run::enter_stage(space, &mut src_s, chu, threads)?;
            let weights: Vec<f32> = soft.iter().map(|&k| dest_cells[k].2).collect();
            let (out, changed) = blend(&dest_s, &src_s, &weights, ch);
            for (k, &(x, y, w)) in dest_cells.iter().enumerate() {
                if w >= 1.0 {
                    let i = at_buf(x as i64, y as i64);
                    buf[i..i + ch].copy_from_slice(&source[k * ch..(k + 1) * ch]);
                }
            }
            write_back(buf, space, out, &changed, chu, threads, |j| {
                let (x, y, _) = dest_cells[soft[j]];
                at_buf(x as i64, y as i64)
            })?;
            // (2) The origin, rebuilt by the fill over the intermediate
            // picture (the destination write included), with the fill
            // numbers the `Move` type states.
            let mut img = buf.to_vec();
            grade_run::enter_stage(space, &mut img, chu, threads)?;
            let dest_s: Vec<f32> = cells
                .iter()
                .flat_map(|&(x, y, _)| {
                    let i = at_buf(x as i64, y as i64);
                    &img[i..i + ch]
                })
                .copied()
                .collect();
            let holes: Vec<(u32, u32)> = cells.iter().map(|&(x, y, _)| (x, y)).collect();
            let filled = fill::fill(
                img,
                frame,
                ch,
                holes,
                7,
                5,
                1,
                &step.field,
                None,
                threads,
                cancel,
            )?;
            let weights: Vec<f32> = cells.iter().map(|c| c.2).collect();
            let (out, changed) = blend(&dest_s, &filled.values, &weights, ch);
            write_back(buf, space, out, &changed, chu, threads, |k| {
                at_buf(cells[k].0 as i64, cells[k].1 as i64)
            })?;
            fill_report = Some(FillReport {
                levels: filled.levels,
                hole_pixels: cells.len() as u64,
                mean_distance: filled.mean_distance,
            });
            // The step wrote at the origin and at the destination: both
            // count, an overlap once. Both lists are in scan order.
            let (mut a, mut b, mut overlap) = (0usize, 0usize, 0usize);
            while a < cells.len() && b < dest_cells.len() {
                let (p, q) = ((cells[a].0, cells[a].1), (dest_cells[b].0, dest_cells[b].1));
                if p == q {
                    overlap += 1;
                    a += 1;
                    b += 1;
                } else if (p.1, p.0) < (q.1, q.0) {
                    a += 1;
                } else {
                    b += 1;
                }
            }
            pixels = (cells.len() + dest_cells.len() - overlap) as u64;
            bounds = match (covered(&cells), covered(&dest_cells)) {
                (Some(x), Some(y)) => Some(union(x, y)),
                (x, y) => x.or(y),
            };
        }
        Kind::Fill {
            patch,
            iterations,
            seed,
        } => {
            // Sources can lie anywhere, so a live fill always has the whole
            // frame (`needs` reads it).
            if (window.x, window.y, window.width, window.height) != (0, 0, frame.0, frame.1) {
                return Err(PixlError::grade(
                    "retouch",
                    "a content-aware fill ran over part of the frame",
                ));
            }
            let mut img = buf.to_vec();
            grade_run::enter_stage(space, &mut img, chu, threads)?;
            let dest_s: Vec<f32> = cells
                .iter()
                .flat_map(|&(x, y, _)| {
                    let i = at_buf(x as i64, y as i64);
                    &img[i..i + ch]
                })
                .copied()
                .collect();
            let holes: Vec<(u32, u32)> = cells.iter().map(|&(x, y, _)| (x, y)).collect();
            // The source area, rasterised over the whole frame with no
            // feather: which pixels a candidate patch may lie inside.
            let source_mask: Option<Vec<bool>> = if step.source_contours.is_empty() {
                None
            } else {
                let mut plane = vec![0f32; (frame.0 * frame.1) as usize];
                mask_raster::rasterise_pixels(
                    &step.source_contours,
                    FillRule::NonZero,
                    &Window::full(frame.0, frame.1),
                    &mut plane,
                    threads,
                );
                Some(plane.iter().map(|&v| v > 0.0).collect())
            };
            let filled = fill::fill(
                img,
                frame,
                ch,
                holes,
                patch,
                iterations,
                seed,
                &step.field,
                source_mask.as_deref(),
                threads,
                cancel,
            )?;
            let weights: Vec<f32> = cells.iter().map(|c| c.2).collect();
            let (out, changed) = blend(&dest_s, &filled.values, &weights, ch);
            write_back(buf, space, out, &changed, chu, threads, |k| {
                at_buf(cells[k].0 as i64, cells[k].1 as i64)
            })?;
            fill_report = Some(FillReport {
                levels: filled.levels,
                hole_pixels: cells.len() as u64,
                mean_distance: filled.mean_distance,
            });
        }
        Kind::Remove { crop } => {
            let (Some(model), Some(moves)) = (step.model.as_ref(), moves) else {
                return Err(PixlError::grade(
                    "retouch",
                    "a remove step without its model",
                ));
            };
            let (values, report) = remove::remove(
                buf,
                ch,
                window,
                crop,
                &cells,
                model,
                moves,
                &step.field,
                threads,
                cancel,
                sessions,
            )?;
            let mut dest_s: Vec<f32> = cells
                .iter()
                .flat_map(|&(x, y, _)| {
                    let i = at_buf(x as i64, y as i64);
                    &buf[i..i + ch]
                })
                .copied()
                .collect();
            let mut result = values;
            grade_run::enter_stage(space, &mut dest_s, chu, threads)?;
            grade_run::enter_stage(space, &mut result, chu, threads)?;
            let weights: Vec<f32> = cells.iter().map(|c| c.2).collect();
            let (out, changed) = blend(&dest_s, &result, &weights, ch);
            write_back(buf, space, out, &changed, chu, threads, |k| {
                at_buf(cells[k].0 as i64, cells[k].1 as i64)
            })?;
            remove_report = Some(report);
        }
        Kind::PetEye { amount, level } => {
            // The pupils' cells, and with catchlights every pixel one of
            // them covers too: one pass in the space, the pupils filled
            // first and each catchlight painted over what is there.
            let lights: Vec<(Vec<f32>, &LightPlan)> = step
                .lights
                .iter()
                .map(|l| {
                    (
                        coverage_of(&l.contours, l.feather_px, l.edge, l.raster, frame, threads),
                        l,
                    )
                })
                .collect();
            let light_at = |plane: &[f32], l: &LightPlan, x: u32, y: u32| {
                let (t, r) = (l.support, l.raster);
                if x >= t.x && x < t.x + t.width && y >= t.y && y < t.y + t.height {
                    plane[((y - r.y) * r.width + (x - r.x)) as usize]
                } else {
                    0.0
                }
            };
            let all: Vec<(u32, u32, f32)> = if lights.is_empty() {
                cells
            } else {
                let t = step.writes;
                let mut all = Vec::new();
                for y in t.y..t.y + t.height {
                    for x in t.x..t.x + t.width {
                        let inside =
                            x >= s.x && x < s.x + s.width && y >= s.y && y < s.y + s.height;
                        let w = if inside { at_plane(x, y) } else { 0.0 };
                        if w > 0.0 || lights.iter().any(|(p, l)| light_at(p, l, x, y) > 0.0) {
                            all.push((x, y, w));
                        }
                    }
                }
                pixels = all.len() as u64;
                bounds = covered(&all);
                all
            };
            let mut dest_s: Vec<f32> = all
                .iter()
                .flat_map(|&(x, y, _)| {
                    let i = at_buf(x as i64, y as i64);
                    &buf[i..i + ch]
                })
                .copied()
                .collect();
            grade_run::enter_stage(space, &mut dest_s, chu, threads)?;
            let mut out = dest_s.clone();
            let mut changed = Vec::with_capacity(all.len());
            for (k, &(x, y, w)) in all.iter().enumerate() {
                let px = &mut out[k * ch..(k + 1) * ch];
                if w > 0.0 {
                    for v in px.iter_mut() {
                        let filled = *v + amount * (level - *v);
                        *v = if w >= 1.0 {
                            filled
                        } else {
                            *v + w * (filled - *v)
                        };
                    }
                }
                for (plane, l) in &lights {
                    let c = light_at(plane, l, x, y);
                    if c > 0.0 {
                        for v in px.iter_mut() {
                            *v = if c >= 1.0 {
                                l.level
                            } else {
                                *v + c * (l.level - *v)
                            };
                        }
                    }
                }
                changed.push(
                    px.iter()
                        .zip(&dest_s[k * ch..(k + 1) * ch])
                        .any(|(a, b)| a.to_bits() != b.to_bits()),
                );
            }
            write_back(buf, space, out, &changed, chu, threads, |k| {
                at_buf(all[k].0 as i64, all[k].1 as i64)
            })?;
        }
        Kind::RedEye { desaturate, darken } => {
            let mut dest_s: Vec<f32> = cells
                .iter()
                .flat_map(|&(x, y, _)| {
                    let i = at_buf(x as i64, y as i64);
                    &buf[i..i + ch]
                })
                .copied()
                .collect();
            grade_run::enter_stage(space, &mut dest_s, chu, threads)?;
            let mut target = dest_s.clone();
            for px in target.chunks_exact_mut(ch) {
                let floor = px[0].min((px[1] + px[2]) / 2.0);
                px[0] += desaturate * (floor - px[0]);
                if darken > 0.0 {
                    for v in px.iter_mut() {
                        *v *= 1.0 - darken;
                    }
                }
            }
            let weights: Vec<f32> = cells.iter().map(|c| c.2).collect();
            let (out, changed) = blend(&dest_s, &target, &weights, ch);
            write_back(buf, space, out, &changed, chu, threads, |k| {
                at_buf(cells[k].0 as i64, cells[k].1 as i64)
            })?;
        }
    }
    let mut line = format!("{}: {pixels} px", step.describe);
    if pixels == 0 && step.refine.is_some() {
        line.push_str(", the refine selected nothing, so the step changed nothing");
    }
    if let Some(h) = &heal_report {
        line.push_str(&format!(
            ", membrane on {} ring px, {} cycle(s), residual {:.1e}{}",
            h.ring_pixels,
            h.cycles,
            h.residual,
            if h.converged { "" } else { " (cycle limit)" }
        ));
    }
    if let Some(f) = &fill_report {
        line.push_str(&format!(
            ", {} level(s), mean patch distance {:.2e}",
            f.levels, f.mean_distance
        ));
    }
    if let Some(r) = &remove_report {
        line.push_str(&format!(
            ", crop {}x{} at {},{} on a {}x{} grid, {} grid px filled, {}, run {} ms",
            r.crop.width,
            r.crop.height,
            r.crop.x,
            r.crop.y,
            r.grid_width,
            r.grid_height,
            r.hole_grid_pixels,
            match r.session_wait_ms {
                Some(wait) => format!("on a session after {wait} ms"),
                None => format!("load {} ms", r.load_ms),
            },
            r.run_ms
        ));
    }
    Ok(RetouchStepReport {
        ran: true,
        pixels,
        bounds,
        heal: heal_report,
        fill: fill_report,
        remove: remove_report,
        line,
    })
}

/// `in + w (r − in)` per pixel (`r` itself at `w = 1`), and whether each
/// pixel's result differs, bit for bit, from what went in.
fn blend(dest: &[f32], result: &[f32], weights: &[f32], ch: usize) -> (Vec<f32>, Vec<bool>) {
    let mut out = Vec::with_capacity(dest.len());
    let mut changed = Vec::with_capacity(weights.len());
    for (k, &w) in weights.iter().enumerate() {
        let (d, r) = (&dest[k * ch..(k + 1) * ch], &result[k * ch..(k + 1) * ch]);
        let mut moved = false;
        for c in 0..ch {
            let v = if w >= 1.0 {
                r[c]
            } else {
                d[c] + w * (r[c] - d[c])
            };
            moved |= v.to_bits() != d[c].to_bits();
            out.push(v);
        }
        changed.push(moved);
    }
    (out, changed)
}

/// Back out of the space, and into the buffer where a pixel moved.
fn write_back(
    buf: &mut [f32],
    space: &StagePlan,
    mut values: Vec<f32>,
    changed: &[bool],
    ch: u8,
    threads: usize,
    at: impl Fn(usize) -> usize,
) -> Result<(), PixlError> {
    grade_run::leave_stage(space, &mut values, ch, threads)?;
    let ch = ch as usize;
    for (k, &moved) in changed.iter().enumerate() {
        if moved {
            let i = at(k);
            buf[i..i + ch].copy_from_slice(&values[k * ch..(k + 1) * ch]);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_remove_crop_grows_to_the_grid_and_stays_in_the_frame() {
        use crate::ai::segment::SegmentSize;
        let frame = MaskBounds {
            x: 0,
            y: 0,
            width: 1000,
            height: 600,
        };
        let hole = MaskBounds {
            x: 480,
            y: 280,
            width: 60,
            height: 40,
        };
        let fixed = SegmentSize::Fixed {
            width: 512,
            height: 256,
        };
        // Small: the grid's own size, centred on the hole, 1:1.
        let c = remove_crop(hole, 0.5, fixed, frame);
        assert_eq!((c.width, c.height), (512, 256));
        assert!(c.x <= hole.x && c.x + c.width >= hole.x + hole.width);
        // Large: the context (300 × 280), then the grid's 2:1 aspect.
        let c = remove_crop(hole, 2.0, fixed, frame);
        assert_eq!((c.width, c.height), (560, 280), "{c:?}");
        // Larger than the frame allows: the aspect gives way to the frame.
        let c = remove_crop(hole, 4.0, fixed, frame);
        assert_eq!((c.x, c.width, c.height), (0, 1000, 520), "{c:?}");
        // At the frame's edge: moved inside, never past it.
        let edge = MaskBounds { x: 950, ..hole };
        let c = remove_crop(edge, 0.5, fixed, frame);
        assert_eq!((c.x + c.width, c.width), (1000, 512));
        // A dynamic grid keeps the grown box as it is.
        let dynamic = SegmentSize::LongestSide {
            longest: 96,
            multiple: 8,
        };
        let c = remove_crop(hole, 1.0, dynamic, frame);
        assert_eq!((c.width, c.height), (60 + 2 * 60, 40 + 2 * 60));
    }

    #[test]
    fn a_disc_polygon_stays_within_a_64th_of_a_pixel() {
        for r in [0.7, 3.0, 40.0, 900.0, 2500.0] {
            let n = vertices(r);
            let sag = r * (1.0 - (std::f64::consts::PI / n as f64).cos());
            assert!(sag <= 1.0 / 64.0 + 1e-12, "r {r}: {n} vertices sag {sag}");
        }
    }

    #[test]
    fn a_stroke_is_the_union_of_its_capsules() {
        // Two segments meeting at a right angle: every point within r of
        // the polyline is inside, every point farther than r + 1 outside.
        let pts = [(20.0, 20.0), (80.0, 20.0), (80.0, 70.0)];
        let r = 6.0;
        let contours: Vec<_> = pts.windows(2).map(|s| capsule(s[0], s[1], r)).collect();
        let window = Window::full(100, 100);
        let mut plane = vec![0f32; 100 * 100];
        mask_raster::rasterise_pixels(&contours, FillRule::NonZero, &window, &mut plane, 3);
        let dist = |x: f64, y: f64| {
            pts.windows(2)
                .map(|s| {
                    let (a, b) = (s[0], s[1]);
                    let (vx, vy) = (b.0 - a.0, b.1 - a.1);
                    let t =
                        (((x - a.0) * vx + (y - a.1) * vy) / (vx * vx + vy * vy)).clamp(0.0, 1.0);
                    (x - a.0 - t * vx).hypot(y - a.1 - t * vy)
                })
                .fold(f64::MAX, f64::min)
        };
        for y in 0..100 {
            for x in 0..100 {
                let d = dist(x as f64 + 0.5, y as f64 + 0.5);
                let v = plane[y * 100 + x];
                if d < r - 1.0 {
                    assert_eq!(v, 1.0, "({x}, {y}) at {d}");
                }
                if d > r + 1.0 {
                    assert_eq!(v, 0.0, "({x}, {y}) at {d}");
                }
            }
        }
    }

    #[test]
    fn the_needed_rectangle_follows_sources_back_through_the_steps() {
        let spot = |c: (f32, f32), o: (f32, f32)| {
            RetouchStep::Clone(Spot {
                shape: SpotShape::Circle {
                    centre: Point { x: c.0, y: c.1 },
                    radius: 0.02,
                },
                source_offset: Point { x: o.0, y: o.1 },
                feather: Feather::NONE,
                refine: None,
                opacity: 1.0,
            })
        };
        let retouch = Retouch {
            space: GradeSpace::LinearWorking,
            steps: vec![
                // Writes the second step's source, from (0.8, 0.8); far from
                // the region.
                spot((0.8, 0.4), (0.0, 0.4)),
                // Writes into the region from (0.8, 0.4).
                spot((0.2, 0.4), (0.6, 0.0)),
                // Far away, and nothing it writes is read: not needed.
                spot((0.9, 0.1), (-0.1, 0.0)),
            ],
        };
        let g = plan_geometry(
            &retouch,
            "retouch",
            (1000, 1000),
            3,
            crate::limits::Cap::NONE,
        )
        .unwrap();
        let region = MaskBounds {
            x: 150,
            y: 350,
            width: 100,
            height: 100,
        };
        let (need, live) = g.needs(region);
        assert_eq!(live, vec![true, true, false]);
        // Through the first step's source at (0.8, 0.8).
        assert!(
            need.x + need.width >= 820 && need.y + need.height >= 820,
            "{need:?}"
        );
    }
}
