//! Document layers: a stack of layers rendered onto one document.
//!
//! [`Document`] is a width, a height and an ordered list of
//! [`DocumentLayer`]s, first at the bottom. It lowers to graph nodes
//! (`crate::graph::lower::document::graph_from_document`): every layer's
//! content, styles, mask, transform and blend becomes nodes, and the graph
//! executor checks each node's samples with `crate::sanity::Checks`. It is
//! caller-driven like the rest of the engine: every layer states its
//! opacity, its blend, its mask and its transform, and nothing is guessed.
//! A combination PIXL will not perform is refused by the name of the field
//! to change.
//!
//! All colours in this module are **linear PixlRGB working-space values**
//! (the same space the grade runs in): `Solid` colours, gradient ends,
//! vector paints, text and paint colours, and the returned [`Image`], which
//! is straight-alpha `f32`, four channels, [`Depth::F32`]. The one exception
//! is an `Image` layer's picture, whose colour is resolved exactly as an
//! overlay's is — its own ICC profile, its `cICP`, else assumed sRGB — and
//! taken into the working space before it is placed.
//!
//! ## How a layer composites
//!
//! Each layer's kind becomes a picture in layer space, which is moved by the
//! layer's [`LayerTransform`] and composited onto the backdrop with the W3C
//! source-over-with-blend formula, weighted by `α × opacity × mask` (mask 1
//! when `None`). The canvas is always under the stack. A mask is evaluated
//! on the backdrop as the layer found it, cut to the canvas, like a grade
//! layer's: its fractions are of the canvas. `opacity` outside `0..=1` is
//! refused. A disabled layer, or one at opacity 0, becomes no node: it
//! touches no sample and its other fields are not read (a pass-through group
//! at opacity 0 is still lowered). Everything is a per-pixel function of
//! position alone, so the result is bit-identical at any thread count.
//!
//! ## Stated approximations
//!
//! - **Stroke joins render round.** A stroke's coverage is the distance to
//!   the flattened polyline (segment union), which rounds every join; the
//!   stated `join`/`miter_limit` are validated but `Miter` and `Bevel` paint
//!   the round outline in this version. Caps are honoured.
//! - **Stroke alignment** shifts the band for a closed subpath
//!   (`Inside`/`Outside` are bands against the path edge, by signed
//!   distance). An open subpath has no inside, so its stroke is centred
//!   regardless of `align`, and a **dashed** stroke is likewise centred
//!   (its dashes are walked along the arc length; dash ends are butt caps).
//! - **An inverted path** fills the complement of its area on the canvas
//!   rectangle.
//! - **A `Paint` layer's strokes** are placed in fractions of the document
//!   frame ([`BrushStrokes`]) and clipped to the document rectangle in layer
//!   space before the layer transform applies. Its [`PaintDynamics`] are a
//!   per-dab pre-pass (hash jitter/scatter, see [`PaintDynamics`]); its
//!   [`PaintTip`] is `Round` (the mask-stroke plan, bit-identical to the
//!   undynamiced paint at identity dynamics), `Square` or `Flat` (the
//!   segment-swept models on [`PaintTip`]).
//! - **`Smudge`/`Mixer` layers** carry colour along their strokes by a
//!   pickup model (see [`DocumentLayerKind::Smudge`]): the model runs on
//!   the backdrop itself, so their strokes are document-space; a transform
//!   or a liquify is refused by `transform` / `liquify`. An **`Erase`**
//!   layer is destination-out on the backdrop's alpha (colour kept,
//!   straight alpha; see [`DocumentLayerKind::Erase`]) and also refuses a
//!   blend other than `Normal` and any styles. A **`PatternPaint`** layer
//!   stamps its tile clipped by its strokes' coverage, sampled in document
//!   coordinates.
//! - **An `Adjustment` layer** runs its [`GradeLayer`] through the grade
//!   executor on the backdrop's colour cut to the canvas, then applies the
//!   outer `blend`, `opacity` and mask to the colour; the backdrop's alpha is
//!   left as it was. A transform, styles or liquify on it are refused. See
//!   [`DocumentLayerKind::Adjustment`].
//! - **A `PassThrough` group** composites its children directly onto the
//!   backdrop. Its opacity and mask mix that result with the backdrop,
//!   colour and alpha, premultiplied. A blend other than `Normal`, a
//!   transform (a moved group is an isolated group), styles or liquify are
//!   refused.
//! - **Image sampling** through the transform honours the layer's stated
//!   `Resampler` as a per-pixel kernel over the premultiplied picture
//!   (`Nearest`/`Bilinear`/`CatmullRom`/`Lanczos3`); `Ai` is refused.
//! - **Layer styles** ([`LayerStyle`]) render from the content's alpha
//!   silhouette, grown by zeros as far as the widest style reaches (a blur's
//!   `⌈3σ⌉`, a stroke's width), before the layer transform. Radius and size
//!   are at most 1000, a stroke width at most 1000, a shadow offset at most
//!   ±4096 (refused by `styles[j].…`).
//! - **Warp and liquify** are inverse-warp approximations stated on
//!   [`WarpGrid`]/[`LiquifyDab`]: affine inverse, subtract the liquify
//!   field there, subtract the warp field there, then sample.
//! - **A `SmartImage` layer's filters** grade the premultiplied linear
//!   colour (alpha untouched), as an `Adjustment` layer grades its
//!   backdrop.
//! - **Seam carving** ([`carve_image`]) is a standalone shrink-only helper
//!   on a called-for [`Image`]; there is no carve layer kind — a caller
//!   carves the source file then places it with an `Image` layer.

use std::any::Any;
use std::borrow::Cow;
use std::fmt::Display;
use std::sync::{Arc, LazyLock};

use sha2::{Digest, Sha256};

use crate::color::grade::{Blend, GradeLayer, GradeStage};
pub(crate) use crate::color::mask::FillRule;
use crate::color::mask::{BrushStroke, BrushStrokes, Dab, Mask, MaskBounds, RasterRef};
use crate::color::mask_run;
use crate::color::mask_stroke::{
    self, Brush, Grain, Placed, Segment, Stamp, StrokePlan, Texture, Turns,
};
use crate::color::{ColourSpaceRef, Resolved, cms};
use crate::error::PixlError;
use crate::framing::Window;
use crate::graph::Rect as GraphRect;
use crate::graph::{NodeKey, RenderCache};
use crate::image::Image;
use crate::limits::Cap;
use crate::request::{Depth, Resampler};
use crate::resize;
use crate::vector_ops::WidthProfile;

/// What a document content node needs while it paints.
#[derive(Clone, Copy)]
pub(crate) struct RunCtx<'a> {
    pub(crate) threads: usize,
    pub(crate) cap: Cap<'a>,
    pub(crate) width: u32,
    pub(crate) height: u32,
    /// The rectangle to make (`cx.rect`); `None` makes the whole canvas.
    pub(crate) rect: Option<GraphRect>,
    /// The caller's cache, where tiles and tips read once are kept.
    pub(crate) cache: Option<&'a RenderCache>,
}

/// A document to composite: a size and its layers, bottom first.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Document {
    /// Canvas width in pixels, at least 1.
    pub width: u32,
    /// Canvas height in pixels, at least 1 (0 is refused by `width`).
    pub height: u32,
    /// At least one. Painting order: the first layer is at the bottom.
    pub layers: Vec<DocumentLayer>,
}

/// One layer of a document: a kind, posed by a transform, composited with an
/// opacity, a blend and an optional mask — the whole layer contract stated
/// by the caller, as on a [`GradeLayer`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct DocumentLayer {
    /// Carried into the report so a host can match a line to its layer.
    /// Never interpreted, never required to be unique, may be empty.
    pub name: String,
    /// `false` leaves the backdrop exactly as it was: the layer (and, for a
    /// group, every child) becomes no node.
    pub enabled: bool,
    /// `0.0..=1.0` (refused outside it), multiplying the layer's sampled
    /// alpha. `0.0` composites nothing.
    pub opacity: f32,
    /// How the sampled layer combines with the backdrop, and in which space
    /// the blend formula runs — a [`Blend`], exactly as a grade layer's.
    pub blend: Blend,
    /// Where the layer applies, evaluated on the backdrop as this layer
    /// found it. `None` is the whole document.
    pub mask: Option<Mask>,
    /// Where the layer's own picture sits in the document (see
    /// [`LayerTransform`]). All stated by the caller; there is no default.
    pub transform: LayerTransform,
    /// What the layer paints.
    pub kind: DocumentLayerKind,
    /// Layer styles (drop shadow, glows, stroke, bevel, overlay fill),
    /// stated in listed order. Empty is none — there is no default style.
    /// Styles are validated even on a disabled layer, but applied only when
    /// the layer composites. See [`LayerStyle`] for the stated order.
    pub styles: Vec<LayerStyle>,
    /// Liquify dabs, in layer space (see [`LiquifyStroke`]). Empty is no
    /// liquify. Validated even on a disabled layer, applied only when the
    /// layer composites.
    pub liquify: Vec<LiquifyStroke>,
}

/// How a layer's picture maps into the document, in pixels:
///
/// ```text
/// doc = R(θ) · (p · scale − anchor) + anchor + offset
/// ```
///
/// `p` is a point in layer space and `anchor` is a layer-space point the
/// scaling and rotation pivot around; `offset` then moves the result in
/// document space. Identity is `scale [1, 1]`, `rotation_degrees 0`,
/// `offset [0, 0]` (any `anchor` then also maps identically) — stated by
/// the caller, never filled in. A negative scale mirrors on that axis.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LayerTransform {
    /// Where the result moves, `[x, y]` in document pixels.
    pub offset: [f32; 2],
    /// Factors along `[x, y]`; negative mirrors.
    pub scale: [f32; 2],
    /// Degrees about `anchor`; positive turns clockwise on screen.
    pub rotation_degrees: f32,
    /// The pivot of scale and rotation, in layer pixels.
    pub anchor: [f32; 2],
    /// A warp grid over the layer content's bounding box, or `None` for the
    /// affine alone. A stated warp is part of the transform: a PassThrough
    /// group (identity transform only) refuses one by `transform`.
    pub warp: Option<WarpGrid>,
}

/// A displacement grid spanning the layer content's bounding box
/// (`origin..origin + size` of the rasterised, styled content), with
/// `cols` × `rows` nodes in row-major order. Node `(c, r)` sits at the
/// fraction `(c / (cols − 1), r / (rows − 1))` of that box; `offsets[r *
/// cols + c]` is its displacement in layer pixels. Sampling is the stated
/// inverse approximation: the affine inverse gives a layer point `p`, the
/// liquify field (if any) is subtracted at `p`, then the bilinearly sampled
/// warp displacement is subtracted at the result, and the content is
/// sampled there — identity when `warp` is `None`. `cols` and `rows` are
/// each at least 2 and `offsets` holds exactly `cols * rows` finite vectors.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct WarpGrid {
    /// Nodes across, at least 2.
    pub cols: u32,
    /// Nodes down, at least 2.
    pub rows: u32,
    /// One `[x, y]` displacement a node in layer pixels, row-major, `cols * rows` of them, all
    /// finite.
    pub offsets: Vec<[f32; 2]>,
}

/// One liquify stroke: dabs applied in order, their displacement fields
/// summed (see [`LiquifyDab`]).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LiquifyStroke {
    /// At least one dab.
    pub dabs: Vec<LiquifyDab>,
}

/// One liquify dab, in fractions of the layer content's bounding box (the
/// styled content's box, as for [`WarpGrid`]): `x`/`y` are fractions along
/// the box's width/height, `radius` is a fraction of the box's shorter
/// side, and `push` is a displacement in layer pixels at the dab centre.
/// At a point `p` a dab contributes `push · s(1 − |p − c| / r)` for
/// `|p − c| < r` (0 outside), where `s(u) = u²(3 − 2u)` is the smoothstep
/// falloff the brush stroke uses at softness 1; overlapping dabs sum, and
/// the total displacement is clamped in magnitude to the content box's
/// diagonal. Sampling subtracts the field at the affine-inverse point,
/// before the warp step (see [`WarpGrid`]).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LiquifyDab {
    /// Along the content box's width, as a fraction, `-1..=2`.
    pub x: f32,
    /// Along the content box's height, as a fraction, `-1..=2`.
    pub y: f32,
    /// A fraction of the box's shorter side, above 0 and at most 2.
    pub radius: f32,
    /// Displacement at the centre, `[x, y]` in layer pixels, within ±1000000.
    pub push: [f32; 2],
}

/// One layer style. Styles are derived from the content's alpha silhouette
/// in layer space, before the transform sampling (the styled buffer may be
/// larger than the content; its origin shifts accordingly).
///
/// Application order (stated): the under styles — `DropShadow`,
/// `OuterGlow` and an `Outside` `Stroke` — composite under the content in
/// listed order (each over the previous underlay); then the content; then
/// the over styles — an `Inside`/`Centre` `Stroke`, `InnerGlow`, `Bevel`
/// and `OverlayFill` — over the content in listed order. A `Stroke` is
/// therefore painted under the content for `Outside` and over it for
/// `Inside`/`Centre`.
///
/// Blurs are a separable Gaussian with σ = the style's `radius` in layer
/// pixels (kernel `exp(−j²/2σ²)` for `|j| ≤ ⌈3σ⌉`, normalised, zero
/// padding outside the content); `radius` 0 is the sharp silhouette, no
/// blur. Colours are linear PixlRGB triples; `opacity` is `0..=1`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum LayerStyle {
    /// The blurred alpha silhouette, shifted by `offset` layer pixels and
    /// painted in `colour` at `opacity`, under the content.
    DropShadow {
        /// Linear PixlRGB.
        colour: [f32; 3],
        /// `0..=1`.
        opacity: f32,
        /// `[x, y]` in layer pixels, each within ±4096.
        offset: [f32; 2],
        /// The blur's sigma in layer pixels, `0..=1000`.
        radius: f32,
    },
    /// The blurred alpha dilation, painted in `colour` at `opacity`, under
    /// the content.
    OuterGlow {
        /// Linear PixlRGB.
        colour: [f32; 3],
        /// `0..=1`.
        opacity: f32,
        /// The blur's sigma in layer pixels, `0..=1000`.
        radius: f32,
    },
    /// A glow inside the silhouette's edge: at each pixel,
    /// `opacity · alpha · (1 − blurred alpha)`, painted in `colour` over
    /// the content. `radius` 0 (no blur) gives no inner glow.
    InnerGlow {
        /// Linear PixlRGB.
        colour: [f32; 3],
        /// `0..=1`.
        opacity: f32,
        /// The blur's sigma in layer pixels, `0..=1000`.
        radius: f32,
    },
    /// A band against the alpha silhouette's edge, at `width` layer pixels,
    /// painted with `paint`. The band is read from a signed distance to
    /// the edge (negative inside), computed by a two-pass chamfer
    /// (Manhattan) distance transform of the `alpha > 0.5` mask at content
    /// resolution: `Centre` is `|d| ≤ width/2`, `Outside` is
    /// `0 < d ≤ width`, `Inside` is `−width ≤ d < 0`, with half-pixel
    /// coverage at the band's edges. The paint's alpha (1 for a solid or
    /// gradient, a pattern texel's own for a pattern) multiplies the band.
    Stroke {
        /// Band width in layer pixels, `0..=1000`.
        width: f32,
        /// What fills the band.
        paint: VectorPaint,
        /// Which side of the silhouette's edge the band takes.
        align: StrokeAlign,
    },
    /// A simplified bevel (emboss) from the blurred alpha (σ = `size`):
    /// the height is the blurred alpha, its gradient gives the inward
    /// surface direction `u`, and with light direction
    /// `L = (cos θ, sin θ)` (θ = `angle_degrees`, y down; 270° is light
    /// from above) the facing `t = −u·L` mixes the pixel toward
    /// `highlight` (t > 0) or `shadow` (t < 0) by
    /// `clamp(|∇h| · (2·size + 1), 0, 1) · |t|`, clipped to the content
    /// alpha. Flat interiors (no gradient) are unchanged.
    Bevel {
        /// The blur's sigma in layer pixels, `0..=1000`, which sets the bevel's breadth.
        size: f32,
        /// Linear PixlRGB toward the light.
        highlight: [f32; 3],
        /// Linear PixlRGB away from the light.
        shadow: [f32; 3],
        /// The light's direction in degrees, x right and y down; 270 is from above.
        angle_degrees: f32,
    },
    /// `paint` clipped to the alpha silhouette and composited over the
    /// content. A solid or gradient paint is opaque (alpha 1); a pattern
    /// paint contributes its texels' alpha.
    OverlayFill {
        /// What fills the silhouette.
        paint: VectorPaint,
    },
}

impl LayerTransform {}

/// What a layer paints, in its own layer space. Colours are linear PixlRGB
/// triples unless the variant says otherwise.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum DocumentLayerKind {
    /// A picture file, at the picture's own pixels (layer space = the
    /// picture). Its colour is resolved as an overlay's is and taken into
    /// the working space; an HDR picture is refused. `resampler` is the
    /// kernel the transform sampling runs in; `Ai` is refused by
    /// `kind.resampler`.
    Image {
        /// The picture file.
        source: RasterRef,
        /// The kernel the transform samples with; `Ai` is refused.
        resampler: Resampler,
    },
    /// An image with a grade on it: read and linearised exactly as
    /// [`DocumentLayerKind::Image`]'s is, then the colour run through
    /// `filters` (premultiplied by alpha, graded, unpremultiplied; alpha
    /// untouched) by the same grade executor an `Adjustment` layer uses,
    /// then placed as an image layer's content is. An empty `filters` list
    /// is the picture unfiltered.
    SmartImage {
        /// The picture file.
        source: RasterRef,
        /// The kernel the transform samples with; `Ai` is refused.
        resampler: Resampler,
        /// Grade stages applied to the picture, in order.
        filters: Vec<GradeStage>,
    },
    /// One linear PixlRGB colour at alpha 1. Layer space is the document's
    /// size.
    Solid {
        /// Linear PixlRGB.
        colour: [f32; 3],
    },
    /// A straight linear ramp, in linear PixlRGB, between two layer-space
    /// pixel points, clamped at the ends, at alpha 1. Layer space is the
    /// document's size. Coincident ends paint `from`.
    Gradient {
        /// Linear PixlRGB at `start`.
        from: [f32; 3],
        /// Linear PixlRGB at `end`.
        to: [f32; 3],
        /// Where the ramp starts, in layer pixels.
        start: [f32; 2],
        /// Where the ramp ends, in layer pixels.
        end: [f32; 2],
    },
    /// A filled and/or stroked vector path, in layer-space pixels. Fill is
    /// painted first, the stroke over it (see the module's approximations).
    /// At least one of `fill`/`stroke` must be stated.
    Vector {
        /// The shape, in layer pixels.
        path: VectorPath,
        /// The fill paint, or `None` for none.
        fill: Option<VectorPaint>,
        /// The stroke, or `None` for none.
        stroke: Option<VectorStroke>,
    },
    /// One path with an appearance stack: `fills` are painted in order
    /// (the first fill at the bottom, each later fill source-over the
    /// ones before it), then `strokes` are painted in order the same way.
    /// At least one fill or stroke must be stated. This is the stated
    /// paint order here; it is not a claim about any other editor's
    /// appearance stack.
    VectorStack {
        /// The shape all fills and strokes share.
        path: VectorPath,
        /// Fills, bottom first.
        fills: Vec<VectorPaint>,
        /// Strokes, over the fills, bottom first.
        strokes: Vec<VectorStroke>,
    },
    /// Text in the caller's font (see [`TextFont`]), `at` the top-left of
    /// the first line, in layer-space pixels. `'\n'` breaks the line (lines
    /// stack at `size_px × 1.25`, the stated line height). With no `frames`
    /// the text is one unwrapped run — lines
    /// only at `'\n'`, overflow past any edge allowed, as it always was.
    ///
    /// With `frames`, the text wraps word-wise through the frames in
    /// order (threaded frames, Illustrator-style): each frame's width
    /// bounds its lines, its height bounds how many lines it holds, and
    /// text that does not fit flows into the next frame. `at` must then
    /// equal the first frame's origin — refused by `kind.at` otherwise,
    /// because a second, disagreeing origin would be a silent choice,
    /// and PIXL makes none. Text still unplaced after the last frame is
    /// clipped (stated; Illustrator shows a red overflow mark instead).
    /// See [`TextFrame`].
    Text {
        /// The characters; `\n` breaks the line.
        text: String,
        /// The first glyph's top left, in layer pixels.
        at: [f32; 2],
        /// The font size in layer pixels, above 0.
        size_px: f32,
        /// Linear PixlRGB.
        colour: [f32; 3],
        /// The font.
        font: TextFont,
        /// The boxes the text flows through, or empty for one unwrapped run.
        frames: Vec<TextFrame>,
    },
    /// Text along a path: glyphs are placed by arc length along the
    /// flattened path (subpaths in order, concatenated), each glyph's
    /// em-box origin on the path at its arc position and the glyph
    /// rotated by the path tangent there, advancing by each glyph's
    /// advance along the path. There is no kerning — advances are the
    /// font's, in order, and nothing else. `start_offset` is pixels
    /// along the path where the first glyph's origin sits (negative
    /// starts before the path; glyphs originating off the path are not
    /// painted). Every subpath must be open — a closed subpath refuses
    /// by `kind.path.subpaths[i].closed`. `'\n'` is refused by
    /// `kind.text`: a path has no lines to break.
    TextOnPath {
        /// The characters, with no `\n`.
        text: String,
        /// The path the glyphs follow, every subpath open.
        path: VectorPath,
        /// The font size in layer pixels, above 0.
        size_px: f32,
        /// Linear PixlRGB.
        colour: [f32; 3],
        /// The font.
        font: TextFont,
        /// Pixels along the path where the first glyph sits.
        start_offset: f32,
    },
    /// Brush strokes with a colour: the [`BrushStrokes`] coverage (placed in
    /// fractions of the document frame) painted at `colour`, alpha =
    /// coverage. `dynamics` jitter/scatter the dabs per dab (see
    /// [`PaintDynamics`]; the identity row — jitters and scatter `0` — is
    /// bit-identical to painting `strokes` as stated), `tip` shapes
    /// each dab (see [`PaintTip`]; `Round` is the mask-stroke plan) and
    /// `pen` is what a stylus said at each one, applied before the dynamics
    /// (see [`Pen`]). Under a [`PaintTip::Bitmap`] a stroke's `softness`
    /// must be `0`: the picture is the falloff.
    Paint {
        /// Linear PixlRGB.
        colour: [f32; 3],
        /// The strokes, in fractions of the document frame.
        strokes: BrushStrokes,
        /// What the stylus reported.
        pen: Pen,
        /// Per-dab jitter and scatter.
        dynamics: PaintDynamics,
        /// The shape of every dab.
        tip: PaintTip,
    },
    /// Smudge: drag the backdrop's colour along `strokes` (document-space
    /// fractions of the frame, round tips), after PhotoCraft's smudge
    /// (`crates/paint/src/retouch.rs` [`Smudge`]: a colour carried from dab
    /// to dab, laid down under the tip, then re-picked-up). PIXL's stated
    /// model, per stroke, segment by segment: a pickup colour starts at
    /// the backdrop sampled (bilinear, edge-clamped) at the first dab's
    /// centre; each segment paints the current pickup at that segment's
    /// coverage (source-over into the layer's content, so the content's
    /// alpha is the accumulated coverage); then the pickup moves toward
    /// the backdrop sampled at the segment's end dab by `strength`
    /// (`0..=1`: `1` takes the end dab's colour whole, `0` drags the
    /// start colour undiluted). The content composites normally (blend,
    /// opacity, mask honoured), so over an opaque backdrop a fully
    /// covered pixel takes the pickup colour; over transparency the
    /// dragged colour stands at the coverage alpha, the backdrop's stored
    /// (meaningless) colour at transparent pixels being what it is. The
    /// strokes are document-space, so they are read off the backdrop
    /// before any transform: the layer's transform must be identity
    /// (offset `0`, scale `1`, rotation `0`, anchor `0`, no warp — refused
    /// by `transform`) and it may not carry liquify (refused by
    /// `liquify`); layer styles still apply.
    Smudge {
        /// The drag paths, in fractions of the document frame.
        strokes: BrushStrokes,
        /// How far the carried colour takes up the backdrop at each dab, `0..=1`.
        strength: f32,
    },
    /// Mixer brush: like [`DocumentLayerKind::Smudge`]'s pickup model,
    /// after PhotoCraft's Mixer Brush (`crates/paint/src/mixer.rs`: a
    /// loaded paint colour whose pickup well mixes in canvas colour by
    /// wetness), minus its reservoir supply bookkeeping — PIXL states one
    /// number instead: the pickup starts at `colour` (the loaded paint,
    /// laid down whole at the first segment), and after each segment it
    /// moves toward the backdrop sampled at that segment's end dab by
    /// `mix_strength` (`0..=1`; `0` paints `colour` undiluted along the
    /// whole stroke, `1` paints the backdrop's own colour from the second
    /// segment on). Same document-space identity restriction as Smudge,
    /// refused by the same fields.
    Mixer {
        /// The loaded paint, linear PixlRGB.
        colour: [f32; 3],
        /// The brush paths, in fractions of the document frame.
        strokes: BrushStrokes,
        /// How far the loaded colour takes up the backdrop at each dab, `0..=1`.
        mix_strength: f32,
    },
    /// Eraser: destination-out. After the layers below composite, the
    /// backdrop's alpha is multiplied by `1 − coverage × opacity × mask`
    /// under `strokes` (document-space fractions of the frame, round
    /// tips; coverage is the [`BrushStrokes`] plan, flow and pressure
    /// included) and its colour is left exactly as it was — straight-alpha
    /// semantics: the colour of a pixel whose alpha fell is kept, not
    /// premultiplied away. The layer's opacity and mask therefore scale
    /// the erasure; its blend must be `Normal`, destination-out having no
    /// blend (refused by `blend.mode`). Same document-space identity
    /// restriction as Smudge, refused by the same fields.
    Erase {
        /// Where to erase, in fractions of the document frame.
        strokes: BrushStrokes,
    },
    /// Pattern painting: the tile `source` (read and linearised exactly
    /// as an image layer's), repeated in layer space at `scale` times the
    /// source's pixel size and sampled nearest at document coordinates
    /// (wrap repeat, as [`VectorPaint::Pattern`] samples), clipped by the
    /// `strokes` coverage (document-space round tips): content colour is
    /// the texel's, content alpha is `coverage × texel alpha`. Strokes a
    /// tile-period apart therefore stamp the same texel.
    PatternPaint {
        /// The tile picture.
        source: RasterRef,
        /// Where the tile shows, in fractions of the document frame.
        strokes: BrushStrokes,
        /// Tile size as a multiple of the picture's pixels.
        scale: f32,
    },
    /// A nested stack. `Isolated` renders the children onto transparency
    /// and composites the result with this layer's opacity/blend/mask and
    /// transform. `PassThrough` composites the children straight onto the
    /// backdrop, its opacity and mask mixing the result with it; it refuses
    /// a non-`Normal` blend, a transform, styles and liquify, each by its
    /// own field.
    Group {
        /// Whether the children composite onto their own buffer first.
        isolation: GroupIsolation,
        /// The nested layers, bottom first.
        children: Vec<DocumentLayer>,
    },
    /// An adjustment: the backdrop's colour run through a [`GradeLayer`]
    /// (its own opacity, blend and mask honoured inside the grade), then
    /// composited colour-only under this layer's opacity, blend and mask;
    /// the backdrop's alpha is untouched. A transform, styles or liquify are
    /// refused.
    Adjustment {
        /// The grade run on the backdrop.
        layer: GradeLayer,
    },
}

/// Per-dab brush dynamics for a [`DocumentLayerKind::Paint`] layer, after
/// PhotoCraft's shape/scattering/transfer dynamics
/// (`crates/paint/src/dynamics.rs`) and its counter-based randomness
/// (`crates/paint/src/rng.rs`: every random value a pure hash of
/// `(seed, index, stream)`, so a dab's jitter depends only on the seed and
/// the dab's index — never on threading or chunking).
///
/// Applied as a pure pre-pass over a copy of the strokes, inside the
/// rasteriser where the frame size is known, per dab with
/// `dab_global_index` the running index of dabs across the strokes in
/// order. The hash is the engine's SplitMix64 pattern (as
/// `color::grade::dissolve_fraction`): `hash01(seed, index, stream)` keys
/// `seed` into the high half of a `u64` with the index and stream under
/// their own odd multipliers and runs the SplitMix64 finaliser, giving
/// `0..1`. Streams: size `1`, scatter-x `6`, scatter-y `7`, opacity `9`
/// (PhotoCraft's stream numbers). Per dab:
///
/// - `radius *= 1 + (hash01(seed, i, 1) − 0.5) × 2 × size_jitter`, the
///   factor clamped below at `1/1024` so a radius stays positive;
/// - `pressure *= 1 + (hash01(seed, i, 9) − 0.5) × 2 × opacity_jitter`,
///   clamped to `0..=1`;
/// - centre displaced within a uniform disc of radius
///   `scatter × shorter side` (pixels): angle `2π·hash01(seed, i, 6)`,
///   radius `scatter·shorter·√hash01(seed, i, 7)`, converted to frame
///   fractions per axis.
///
/// There is no `Default` and no angle jitter: dabs are round, so an angle
/// would jitter nothing. The identity (no-op) row is `seed` any `u32`
/// with `size_jitter = opacity_jitter = scatter = 0` — every hash term
/// is multiplied by `0`, the adjusted strokes equal the stated ones, and
/// the render is bit-identical at any seed (and to the undynamiced
/// paint). Bytes are deterministic at any thread count: the pre-pass is
/// sequential in dab order, before any parallel rasterisation.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PaintDynamics {
    /// Any `u32`; seeds every per-dab hash above.
    pub seed: u32,
    /// `0..=1`: the radius multiplier above moves by up to this fraction
    /// either way. `1` can halve-to-double a dab.
    pub size_jitter: f32,
    /// `0..=1`: the pressure (flow) multiplier above moves by up to this
    /// fraction either way, clamped to `0..=1` after.
    pub opacity_jitter: f32,
    /// `0..=0.5`: dab centres scatter within this fraction of the frame's
    /// shorter side, in the uniform disc above.
    pub scatter: f32,
}

/// A paint dab's tip shape, applied to every dab of a
/// [`DocumentLayerKind::Paint`] layer. `Round` (the stated no-op variant)
/// is the [`BrushStrokes`] disc with its per-stroke `softness` falloff,
/// rasterised by the mask-stroke plan. `Square` and `Flat` are swept
/// along each segment: at the pixel's nearest point on the segment
/// (radius and pressure interpolated there, exactly as the round plan
/// interpolates), the offset into the tip's frame — `u` along
/// `angle_degrees` (degrees, x-right/y-down, so `90` points down-frame),
/// `v` perpendicular — gives `ρ = max(|u|, |v|)/r` for `Square` (a square
/// of half-side `r`, corners reaching `r√2`) and
/// `ρ = max(|u|/r, |v|/(r/4))` for `Flat` (a bar of length `2r` along the
/// angle, total width `r/2`). Coverage is the round falloff in `ρ`:
/// `1` for `softness 0`, else the smoothstep `(1−ρ)/softness`, times the
/// interpolated pressure; a stroke takes the max over its segments and
/// strokes screen by `flow`, as in the round plan. Where [`Pen`] turns the
/// tip from dab to dab, a swept tip turns the shorter way between them (half
/// a turn changes neither shape). `Bitmap` is stamped at each dab and not
/// swept, so the space between dabs is the caller's.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum PaintTip {
    /// The disc of [`BrushStrokes`], via the mask-stroke plan.
    Round,
    /// The swept square above (`ρ = max(|u|, |v|)/r` in the angle frame).
    Square {
        /// The square's turn in degrees, x right and y down.
        angle_degrees: f32,
    },
    /// The swept bar above: length `2r` along the angle, width `r/2`.
    Flat {
        /// The way the bar's length runs, degrees, x right and y down.
        angle_degrees: f32,
    },
    /// A picture stamped at each dab.
    Bitmap(BitmapTip),
}

/// A tip read from a picture: its longer side spans `2r`, its columns run
/// along `angle_degrees`. A dab lays down its pressure times the picture's
/// ink (bilinear) times what the grain leaves; the stroke takes the most of
/// its dabs, as every tip does.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct BitmapTip {
    /// The tip picture.
    pub source: RasterRef,
    /// Which samples of it are ink.
    pub ink: TipInk,
    /// Degrees, x right and y down.
    pub angle_degrees: f32,
    /// The paper; `None` is a smooth one.
    pub grain: Option<TipGrain>,
}

/// Which of a tip picture's samples are its ink, read as stored
/// (`0..=1`, no colour conversion).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TipInk {
    /// The alpha channel; a picture without one is refused.
    Alpha,
    /// The grey samples, white paints; a colour picture is refused.
    Light,
    /// The grey samples, black paints; a colour picture is refused.
    Dark,
}

/// Paper under a [`BitmapTip`]: a picture fixed to the document's origin and
/// repeated. Where it holds `g`, a dab keeps `1 − depth·(1 − g)` of its ink.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TipGrain {
    /// The paper picture.
    pub source: RasterRef,
    /// Which samples of it hold ink.
    pub ink: TipInk,
    /// Document pixels a texel, `0.01..=100`.
    pub scale: f32,
    /// `0..=1`; `0` leaves all the ink.
    pub depth: f32,
}

/// What a stylus said along the strokes, beyond the place, radius and
/// pressure each [`Dab`] holds.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Pen {
    /// Nothing: the dabs are painted as they stand.
    Unstated,
    /// One state for each dab of each stroke, and what they do.
    Stated {
        /// One row a stroke, one state a dab.
        states: Vec<Vec<PenState>>,
        /// What the states do to a dab.
        response: PenResponse,
    },
}

/// The stylus at one dab.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PenState {
    /// `0..=90` degrees from upright.
    pub tilt_degrees: f32,
    /// Where it leans: degrees, x right and y down.
    pub azimuth_degrees: f32,
    /// Its turn about its own axis, degrees.
    pub rotation_degrees: f32,
    /// How fast it moves, in shorter sides of the frame a second; at least 0.
    pub speed: f32,
}

/// What the pen does to a dab. With `τ = tilt/90` and
/// `σ = min(speed/full_speed, 1)`:
///
/// - `radius *= (1 + tilt_size·τ)(1 + speed_size·σ)`, the factor held at
///   `1/1024` or more;
/// - `pressure *= (1 + tilt_opacity·τ)(1 + speed_opacity·σ)`, then clamped
///   to `0..=1`;
/// - the tip faces its own angle plus `turn`'s (a `Round` tip has none).
///
/// All sizes and opacities 0 and `turn` `Fixed` leave every dab as it is.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct PenResponse {
    /// How the tip turns.
    pub turn: TipTurn,
    /// `-1..=4`.
    pub tilt_size: f32,
    /// `-1..=1`.
    pub tilt_opacity: f32,
    /// `-1..=4`.
    pub speed_size: f32,
    /// `-1..=1`.
    pub speed_opacity: f32,
    /// The speed at which the speed's effect is whole, in shorter sides of
    /// the frame a second; above 0.
    pub full_speed: f32,
}

/// Which way a tip turns with the pen.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TipTurn {
    /// Not at all.
    Fixed,
    /// With the pen's lean.
    Azimuth,
    /// With the pen's turn about its axis.
    Rotation,
    /// With the stroke: the way from the dab before (the first dab's is the
    /// way to the second; a dab on top of the one before faces 0°).
    Travel,
}

/// Whether a [`DocumentLayerKind::Group`] renders to its own buffer first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum GroupIsolation {
    /// The children are composited together first, then as one layer.
    Isolated,
    /// The children composite straight onto the backdrop.
    PassThrough,
}

/// A cubic-Bézier path in layer-space pixels (y down), after PhotoCraft's
/// `crates/doc/src/vector.rs`: segment `i` runs from `knots[i].anchor` via
/// `knots[i].out_ctrl` and `knots[i+1].in_ctrl` to `knots[i+1].anchor`;
/// closed subpaths add the segment back to the first knot. Every subpath is
/// filled on its own (with `fill_rule`) and folded, in order, into the
/// result with its [`PathOp`]; the first subpath always acts as `Combine`.
/// Subpaths marked `Join` belong to the component before them and are
/// filled together with it. `inverted` inverts the final filled area.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VectorPath {
    /// The shapes, folded in order; at least one.
    pub subpaths: Vec<Subpath>,
    /// How each shape's interior is decided.
    pub fill_rule: FillRule,
    /// Fills the area outside the shape instead.
    pub inverted: bool,
}

/// One run of knots in a [`VectorPath`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Subpath {
    /// Whether the last knot joins back to the first.
    pub closed: bool,
    /// The knots in order; at least one.
    pub knots: Vec<Knot>,
    /// How this subpath combines with those before it.
    pub op: PathOp,
}

impl Subpath {
    /// The operation actually applied for subpath `i` of `path`: the first
    /// subpath always combines, whatever it states.
    fn effective_op(path: &VectorPath, i: usize) -> PathOp {
        if i == 0 {
            PathOp::Combine
        } else {
            path.subpaths[i].op
        }
    }
}

/// A Bézier knot: an anchor and the two handles of the segments leaving and
/// arriving at it. A knot whose handles equal its anchor is a corner.
#[derive(Debug, Clone, Copy, PartialEq, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Knot {
    /// The point on the curve, in layer pixels.
    pub anchor: [f32; 2],
    /// The handle of the segment arriving, in layer pixels.
    pub in_ctrl: [f32; 2],
    /// The handle of the segment leaving, in layer pixels.
    pub out_ctrl: [f32; 2],
}

/// Its three points by field; to a name ([`crate::graph::named`]), their bits
/// in one run, as a path is mostly knots.
impl serde::Serialize for Knot {
    fn serialize<S: serde::Serializer>(&self, to: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        // Taken apart, so that a field added here is named too.
        let Knot {
            anchor,
            in_ctrl,
            out_ctrl,
        } = self;
        if crate::graph::named::naming() {
            return to.serialize_bytes(bytemuck::cast_slice(&[*anchor, *in_ctrl, *out_ctrl]));
        }
        let mut knot = to.serialize_struct("Knot", 3)?;
        knot.serialize_field("anchor", anchor)?;
        knot.serialize_field("in_ctrl", in_ctrl)?;
        knot.serialize_field("out_ctrl", out_ctrl)?;
        knot.end()
    }
}

/// How a subpath combines with the subpaths before it (Photoshop's path
/// operations; see [`VectorPath`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum PathOp {
    /// Combine shapes (union).
    Combine,
    /// Subtract the front shape.
    Subtract,
    /// Intersect shape areas.
    Intersect,
    /// Exclude overlapping shapes (xor).
    Exclude,
    /// Part of the previous subpath's shape component: the component's
    /// subpaths are filled together under the path's fill rule, so an inner
    /// subpath wound the other way cuts a hole.
    Join,
}

impl PathOp {
    /// A component's cover met with what the components before it hold.
    pub(crate) fn fold(self, acc: f64, cov: f64) -> f64 {
        match self {
            PathOp::Combine | PathOp::Join => acc + cov - acc * cov,
            PathOp::Subtract => acc * (1.0 - cov),
            PathOp::Intersect => acc * cov,
            PathOp::Exclude => acc * (1.0 - cov) + cov * (1.0 - acc),
        }
    }
}

/// One stop of a [`VectorPaint`] gradient: a position `0.0..=1.0` along
/// the gradient and its linear PixlRGB colour there. Stops are strictly
/// increasing in position (validated by field).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct GradientStopPaint {
    /// Along the gradient, `0..=1`.
    pub position: f32,
    /// Linear PixlRGB.
    pub colour: [f32; 3],
}

/// A paint for vector fill and stroke. Every colour triple in this module
/// is linear PixlRGB working-space values. Gradient geometry is in
/// layer-space pixels (the same space the path is in), clamped at the
/// ends of the ramp; a pattern repeats its source picture in layer space
/// at `scale` times the source's pixel size and is sampled nearest (no
/// filtering), so tiles stay crisp and repeat seamlessly.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum VectorPaint {
    /// One linear PixlRGB colour.
    Solid([f32; 3]),
    /// A straight ramp through `stops` between `start` and `end`.
    LinearGradient {
        /// At least one stop, positions strictly increasing.
        stops: Vec<GradientStopPaint>,
        /// Position 0 of the ramp, in layer pixels.
        start: [f32; 2],
        /// Position 1 of the ramp, in layer pixels.
        end: [f32; 2],
    },
    /// A ramp through `stops` from `centre` out to `radius` pixels.
    RadialGradient {
        /// At least one stop, positions strictly increasing.
        stops: Vec<GradientStopPaint>,
        /// Position 0 of the ramp, in layer pixels.
        centre: [f32; 2],
        /// Where position 1 falls, in pixels from `centre`, above 0 and at most 1000000.
        radius: f32,
    },
    /// A tiled picture, repeating every `source` pixel-size × `scale`
    /// pixels in both axes (wrap repeat, nearest sampling). The picture
    /// is read and linearised exactly as an image layer's is; its alpha
    /// multiplies the fill/stroke coverage.
    Pattern {
        /// The tile picture.
        source: RasterRef,
        /// `[x, y]` multiples of the picture's pixel size, each above 0 and at most 1000000.
        scale: [f32; 2],
    },
}

/// A shape stroke (Photoshop's shape Stroke options, after PhotoCraft's
/// `ShapeStroke`): every field stated by the caller. Dash lengths and the
/// dash offset are in multiples of `width`, as Photoshop states them.
///
/// Rendered by the **distance-band method**, a stated deviation from
/// PhotoCraft's outline stroke (union of quads/wedges/caps, miter-limit
/// bevel fallback, area-exact round arcs): coverage here is a pixel's
/// signed distance to the flattened path edge tested against the band
/// `align` names, so joins render round (segment union) whatever `join`
/// states, and a dashed stroke is centred with butt dash ends. The fill
/// likewise uses signed-distance coverage (`clamp(0.5 − signed_dist)`)
/// rather than PhotoCraft's exact-area scanline. Curve flattening is the
/// fixed deterministic rule on [`flatten`] below (each cubic subdivided
/// `clamp(ceil(control-polygon-length / 2px), 1, 64)` times), not
/// PhotoCraft's tolerance-bound uniform subdivision. A stated
/// `width_profile` scales the band by the arc-length fraction along
/// its subpath (see the field).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct VectorStroke {
    /// Stroke width in layer-space pixels, finite and `> 0`.
    pub width: f32,
    /// What the stroke is painted with.
    pub paint: VectorPaint,
    /// `0.0..=1.0`, multiplying the stroke's coverage.
    pub opacity: f32,
    /// Which side of the path the band sits.
    pub align: StrokeAlign,
    /// The shape of open ends.
    pub cap: LineCap,
    /// The shape of corners.
    pub join: LineJoin,
    /// The miter limit as a multiple of the width, `1.0..=500.0`. Validated;
    /// joins render round in this version (see the module documentation).
    pub miter_limit: f32,
    /// At most 32 lengths, each `0.0..=10000.0` widths, alternating on/off
    /// starting on; their total is at least `0.01` widths. Empty is solid.
    pub dashes: Vec<f32>,
    /// Dash offset in widths.
    pub dash_offset: f32,
    /// An optional variable-width profile: the stroke width at a point
    /// is `width` times the profile's multiplier at that point's
    /// arc-length fraction along its subpath (`0` at the subpath start,
    /// `1` at its end; a closed subpath measures around the loop). The
    /// live rasteriser covers what any point of the path reaches with its
    /// own width;
    /// `crate::vector_ops::outline_stroke` outlines it, the width
    /// read at each vertex. `None` is a constant width.
    pub width_profile: Option<WidthProfile>,
}

/// Where a stroke sits relative to its path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum StrokeAlign {
    /// The band lies inside a closed subpath.
    Inside,
    /// The band is centred on the path.
    Centre,
    /// The band lies outside a closed subpath.
    Outside,
}

/// How a stroke ends at an open subpath's ends (dash ends are always butt).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum LineCap {
    /// Ends flat at the end point.
    Butt,
    /// A half disc past the end.
    Round,
    /// A half square past the end.
    Square,
}

/// How a stroke joins at a vertex. Validated and stated; joins render round
/// in this version (segment-union distance — see the module documentation).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum LineJoin {
    /// A pointed corner, up to `miter_limit`.
    Miter,
    /// A rounded corner.
    Round,
    /// A cut-off corner.
    Bevel,
}

/// A parametric ("live") shape: the [`VectorPath`] it generates is
/// [`live_shape_path`]'s. Rectangles are `[x, y, w, h]` in layer pixels with
/// corner radii `[tl, tr, br, bl]` (scaled down uniformly where adjacent
/// radii would exceed a side, CSS-style, negatives read as 0).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum LiveShape {
    /// A rectangle with rounded corners.
    Rect {
        /// `[x, y, w, h]` in layer pixels.
        rect: [f32; 4],
        /// `[tl, tr, br, bl]` corner radii in layer pixels.
        radii: [f32; 4],
    },
    /// The ellipse inscribed in the rectangle.
    Ellipse {
        /// `[x, y, w, h]` in layer pixels.
        rect: [f32; 4],
    },
    /// A regular polygon or star inscribed in the rectangle's ellipse, a
    /// vertex at the top centre; `star_ratio` is the inner/outer radius
    /// (`1` a plain polygon). `sides` below 3 reads as 3 here — this helper
    /// has no error channel, unlike `DocumentLayerKind::Vector` validation.
    Polygon {
        /// `[x, y, w, h]` in layer pixels.
        rect: [f32; 4],
        /// Corners of the polygon, or points of the star.
        sides: u32,
        /// Inner over outer radius, `0..=1`; 0 or 1 is a plain polygon.
        star_ratio: f32,
    },
    /// An isosceles triangle filling the rectangle: apex at the centre of
    /// the top edge, then bottom-right, then bottom-left.
    Triangle {
        /// `[x, y, w, h]` in layer pixels.
        rect: [f32; 4],
    },
}

/// The path a [`LiveShape`] generates: one closed subpath, corner or smooth
/// knots, clockwise on screen (y down). Rectangles may be given with a
/// negative width/height (extending left/up from the origin); the ellipse
/// and polygon are inscribed in the rectangle's ellipse. A `star_ratio`
/// outside `0.0..=1.0` is clamped into it; a non-star (0 or 1) is a plain
/// polygon.
pub fn live_shape_path(shape: &LiveShape) -> VectorPath {
    let corner = |p: [f32; 2]| Knot {
        anchor: p,
        in_ctrl: p,
        out_ctrl: p,
    };
    let one = |knots: Vec<Knot>| VectorPath {
        subpaths: vec![Subpath {
            closed: true,
            knots,
            op: PathOp::Combine,
        }],
        fill_rule: FillRule::NonZero,
        inverted: false,
    };
    // Normalise a negative size to extending left/up from (x, y), as
    // PhotoCraft's shapes do.
    let norm = |r: [f32; 4]| {
        let (mut x, mut y, mut w, mut h) = (r[0], r[1], r[2], r[3]);
        if w < 0.0 {
            x += w;
            w = -w;
        }
        if h < 0.0 {
            y += h;
            h = -h;
        }
        [x, y, w, h]
    };
    match *shape {
        LiveShape::Rect { rect, radii } => {
            let [x, y, w, h] = norm(rect);
            let r = clamp_radii(w, h, radii);
            if r.iter().all(|&v| v <= 0.0) {
                return one(vec![
                    corner([x, y]),
                    corner([x + w, y]),
                    corner([x + w, y + h]),
                    corner([x, y + h]),
                ]);
            }
            const KAPPA: f32 = 0.552_284_7;
            let (x1, y1) = (x + w, y + h);
            let [tl, tr, br, bl] = r;
            let mut knots: Vec<Knot> = Vec::new();
            // Each corner arc end-point pair, clockwise from the top edge's
            // right end (PhotoCraft `rounded_rect` with f32 knots).
            let arc = |knots: &mut Vec<Knot>,
                       start: [f32; 2],
                       end: [f32; 2],
                       cs: [f32; 2],
                       ce: [f32; 2],
                       rad: f32| {
                if rad <= 0.0 {
                    knots.push(corner(start));
                    return;
                }
                knots.push(Knot {
                    anchor: start,
                    in_ctrl: start,
                    out_ctrl: cs,
                });
                knots.push(Knot {
                    anchor: end,
                    in_ctrl: ce,
                    out_ctrl: end,
                });
            };
            arc(
                &mut knots,
                [x1 - tr, y],
                [x1, y + tr],
                [x1 - tr + KAPPA * tr, y],
                [x1, y + tr - KAPPA * tr],
                tr,
            );
            arc(
                &mut knots,
                [x1, y1 - br],
                [x1 - br, y1],
                [x1, y1 - br + KAPPA * br],
                [x1 - br, y1],
                br,
            );
            arc(
                &mut knots,
                [x + bl, y1],
                [x, y1 - bl],
                [x + bl - KAPPA * bl, y1],
                [x, y1 - bl + KAPPA * bl],
                bl,
            );
            arc(
                &mut knots,
                [x, y + tl],
                [x + tl, y],
                [x, y + tl - KAPPA * tl],
                [x + tl - KAPPA * tl, y],
                tl,
            );
            // Rotate the last knot (the top-left arc's end) to the front,
            // then drop duplicated consecutive anchors.
            if !knots.is_empty() {
                let last = knots.pop().unwrap_or(corner([x, y]));
                knots.insert(0, last);
            }
            let mut out: Vec<Knot> = Vec::with_capacity(knots.len());
            for kn in knots {
                if let Some(l) = out.last_mut()
                    && l.anchor == kn.anchor
                {
                    l.out_ctrl = kn.out_ctrl;
                    continue;
                }
                out.push(kn);
            }
            if out.len() > 1 && out[0].anchor == out[out.len() - 1].anchor {
                let l = out.pop().unwrap_or(corner([x, y]));
                out[0].in_ctrl = l.in_ctrl;
            }
            one(out)
        }
        LiveShape::Ellipse { rect } => {
            let [x, y, w, h] = norm(rect);
            const KAPPA: f32 = 0.552_284_7;
            let (rx, ry) = (w / 2.0, h / 2.0);
            let (cx, cy) = (x + rx, y + ry);
            let (kx, ky) = (rx * KAPPA, ry * KAPPA);
            let smooth = |a: [f32; 2], ic: [f32; 2], oc: [f32; 2]| Knot {
                anchor: a,
                in_ctrl: ic,
                out_ctrl: oc,
            };
            one(vec![
                smooth([cx, cy - ry], [cx - kx, cy - ry], [cx + kx, cy - ry]),
                smooth([cx + rx, cy], [cx + rx, cy - ky], [cx + rx, cy + ky]),
                smooth([cx, cy + ry], [cx + kx, cy + ry], [cx - kx, cy + ry]),
                smooth([cx - rx, cy], [cx - rx, cy + ky], [cx - rx, cy - ky]),
            ])
        }
        LiveShape::Polygon {
            rect,
            sides,
            star_ratio,
        } => {
            let [x, y, w, h] = norm(rect);
            let sides = sides.max(3) as usize;
            let ratio = star_ratio.clamp(0.0, 1.0);
            let star = ratio > 0.0 && ratio < 1.0;
            let count = if star { sides * 2 } else { sides };
            let (rx, ry) = (w / 2.0, h / 2.0);
            let (cx, cy) = (x + rx, y + ry);
            let knots = (0..count)
                .map(|i| {
                    let a = -std::f32::consts::FRAC_PI_2
                        + std::f32::consts::TAU * i as f32 / count as f32;
                    let k = if star && i % 2 == 1 { ratio } else { 1.0 };
                    corner([cx + rx * k * a.cos(), cy + ry * k * a.sin()])
                })
                .collect();
            one(knots)
        }
        LiveShape::Triangle { rect } => {
            let [x, y, w, h] = norm(rect);
            one(vec![
                corner([x + w / 2.0, y]),
                corner([x + w, y + h]),
                corner([x, y + h]),
            ])
        }
    }
}

fn clamp_radii(w: f32, h: f32, radii: [f32; 4]) -> [f32; 4] {
    let r = radii.map(|v| v.max(0.0));
    let mut f = 1.0f32;
    for (a, b, side) in [
        (r[0], r[1], w),
        (r[1], r[2], h),
        (r[2], r[3], w),
        (r[3], r[0], h),
    ] {
        if a + b > side && a + b > 0.0 {
            f = f.min(side / (a + b));
        }
    }
    r.map(|v| v * f)
}

/// The font of a `Text`/`TextOnPath` layer. A document is rendered by the
/// graph, which shapes real fonts.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum TextFont {
    /// A real font the caller supplies as bytes in `Resources::fonts` under
    /// `key` (shaped and laid out by the graph's text nodes, filled rather
    /// than stroked), with further keys tried per character in order.
    Resource {
        /// The font's key in `Resources::fonts`.
        key: String,
        /// Keys tried in order for characters the font lacks.
        fallback_fonts: Vec<String>,
    },
}

/// One frame of a framed `Text` layer (see [`DocumentLayerKind::Text`]):
/// a rectangle text wraps and threads through, in layer-space pixels.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct TextFrame {
    /// `[x, y, w, h]` in layer pixels; `w` and `h` finite and `> 0`. The
    /// first frame's `[x, y]` must equal the layer kind's `at` (refused
    /// by `kind.at` otherwise); later frames stand wherever stated.
    pub rect: [f32; 4],
    /// Where each laid line sits within the frame's width.
    pub align: TextAlign,
}

/// How a laid line sits within its [`TextFrame`]'s width.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum TextAlign {
    /// Lines start at the frame's left.
    Left,
    /// Lines are centred.
    Centre,
    /// Lines end at the frame's right.
    Right,
}

// ── Validation ───────────────────────────────────────────────────────────────

pub(crate) fn finite(field: impl Display, v: f32) -> Result<(), PixlError> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(PixlError::invalid(
            &field.to_string(),
            format!("must be finite, got {v}"),
        ))
    }
}

pub(crate) fn finite2(field: impl Display, v: [f32; 2]) -> Result<(), PixlError> {
    finite(format_args!("{field}[0]"), v[0])?;
    finite(format_args!("{field}[1]"), v[1])
}

pub(crate) fn finite3(field: impl Display, v: [f32; 3]) -> Result<(), PixlError> {
    finite(format_args!("{field}[0]"), v[0])?;
    finite(format_args!("{field}[1]"), v[1])?;
    finite(format_args!("{field}[2]"), v[2])
}

pub(crate) fn validate_paint(
    paint: &VectorPaint,
    field: impl Display + Copy,
) -> Result<(), PixlError> {
    match paint {
        VectorPaint::Solid(c) => finite3(field, *c),
        VectorPaint::LinearGradient { stops, start, end } => {
            validate_stops(stops, field)?;
            finite2(format_args!("{field}.start"), *start)?;
            finite2(format_args!("{field}.end"), *end)
        }
        VectorPaint::RadialGradient {
            stops,
            centre,
            radius,
        } => {
            validate_stops(stops, field)?;
            finite2(format_args!("{field}.centre"), *centre)?;
            if !radius.is_finite() || *radius <= 0.0 || *radius > 1_000_000.0 {
                return Err(PixlError::invalid(
                    &format!("{field}.radius"),
                    format!("must be finite, greater than 0 and at most 1000000 px, got {radius}"),
                ));
            }
            Ok(())
        }
        VectorPaint::Pattern { scale, .. } => {
            for (i, v) in scale.iter().enumerate() {
                if !v.is_finite() || *v <= 0.0 || *v > 1_000_000.0 {
                    return Err(PixlError::invalid(
                        &format!("{field}.scale[{i}]"),
                        format!("must be finite, greater than 0 and at most 1000000, got {v}"),
                    ));
                }
            }
            Ok(())
        }
    }
}

pub(crate) fn validate_stops(
    stops: &[GradientStopPaint],
    field: impl Display + Copy,
) -> Result<(), PixlError> {
    if stops.is_empty() {
        return Err(PixlError::invalid(
            &format!("{field}.stops"),
            "a gradient needs at least one stop — state a stop for each colour it passes through",
        ));
    }
    let mut prev: Option<f32> = None;
    for (i, s) in stops.iter().enumerate() {
        let sf = format_args!("{field}.stops[{i}]");
        if !s.position.is_finite() || !(0.0..=1.0).contains(&s.position) {
            return Err(PixlError::invalid(
                &format!("{sf}.position"),
                format!("must be finite and within 0..=1, got {}", s.position),
            ));
        }
        if let Some(p) = prev
            && s.position <= p
        {
            return Err(PixlError::invalid(
                &format!("{sf}.position"),
                format!(
                    "stop positions must be strictly increasing, got {} after {p}",
                    s.position
                ),
            ));
        }
        prev = Some(s.position);
        finite3(format_args!("{sf}.colour"), s.colour)?;
    }
    Ok(())
}

pub(crate) fn validate_path(
    path: &VectorPath,
    field: impl Display + Copy,
) -> Result<(), PixlError> {
    if path.subpaths.is_empty() {
        return Err(PixlError::invalid(
            &format!("{field}.subpaths"),
            "a vector path needs at least one subpath",
        ));
    }
    for (si, sp) in path.subpaths.iter().enumerate() {
        let sf = format_args!("{field}.subpaths[{si}]");
        if sp.knots.is_empty() {
            return Err(PixlError::invalid(
                &format!("{sf}.knots"),
                "a subpath needs at least one knot",
            ));
        }
        for (ki, k) in sp.knots.iter().enumerate() {
            let kf = format_args!("{sf}.knots[{ki}]");
            finite2(format_args!("{kf}.anchor"), k.anchor)?;
            finite2(format_args!("{kf}.in_ctrl"), k.in_ctrl)?;
            finite2(format_args!("{kf}.out_ctrl"), k.out_ctrl)?;
        }
    }
    Ok(())
}

pub(crate) fn validate_stroke(
    s: &VectorStroke,
    field: impl Display + Copy,
) -> Result<(), PixlError> {
    if !s.width.is_finite() || s.width <= 0.0 || s.width > 1_000_000.0 {
        return Err(PixlError::invalid(
            &format!("{field}.width"),
            format!(
                "must be finite, greater than 0 and at most 1000000 px, got {}",
                s.width
            ),
        ));
    }
    validate_paint(&s.paint, format_args!("{field}.paint"))?;
    if let Some(profile) = &s.width_profile {
        profile.validate(&format!("{field}.width_profile"))?;
    }
    if !(0.0..=1.0).contains(&s.opacity) {
        return Err(PixlError::invalid(
            &format!("{field}.opacity"),
            format!("must be within 0..=1, got {}", s.opacity),
        ));
    }
    if !s.miter_limit.is_finite() || !(1.0..=500.0).contains(&s.miter_limit) {
        return Err(PixlError::invalid(
            &format!("{field}.miter_limit"),
            format!("must be finite and within 1..=500, got {}", s.miter_limit),
        ));
    }
    if !s.dash_offset.is_finite() || s.dash_offset.abs() > 1_000_000.0 {
        return Err(PixlError::invalid(
            &format!("{field}.dash_offset"),
            format!(
                "must be finite and within ±1000000 widths, got {}",
                s.dash_offset
            ),
        ));
    }
    if s.dashes.len() > 32 {
        return Err(PixlError::invalid(
            &format!("{field}.dashes"),
            format!("at most 32 dash lengths, got {}", s.dashes.len()),
        ));
    }
    for (i, d) in s.dashes.iter().enumerate() {
        if !d.is_finite() || !(0.0..=10_000.0).contains(d) {
            return Err(PixlError::invalid(
                &format!("{field}.dashes[{i}]"),
                format!("must be finite and within 0..=10000 widths, got {d}"),
            ));
        }
    }
    if !s.dashes.is_empty() && s.dashes.iter().sum::<f32>() < 0.01 {
        return Err(PixlError::invalid(
            &format!("{field}.dashes"),
            "the dash pattern's total must be at least 0.01 widths",
        ));
    }
    Ok(())
}

/// The dab ranges [`BrushStrokes`] states, checked here because its own
/// validator is crate-private to the mask model and a disabled paint layer
/// is still validated.
pub(crate) fn validate_strokes(
    s: &BrushStrokes,
    field: impl Display + Copy,
) -> Result<(), PixlError> {
    if s.strokes.is_empty() {
        return Err(PixlError::invalid(
            &format!("{field}.strokes"),
            "a paint layer needs at least one stroke",
        ));
    }
    check_dab_count(
        s.strokes.iter().map(|st| st.dabs.len()).sum(),
        &format!("{field}.strokes"),
    )?;
    for (i, st) in s.strokes.iter().enumerate() {
        let sf = format_args!("{field}.strokes[{i}]");
        if st.dabs.is_empty() {
            return Err(PixlError::invalid(
                &format!("{sf}.dabs"),
                "a stroke needs at least one dab",
            ));
        }
        for (name, v) in [("softness", st.softness), ("flow", st.flow)] {
            if !(0.0..=1.0).contains(&v) {
                return Err(PixlError::invalid(
                    &format!("{sf}.{name}"),
                    format!("must be within 0..=1, got {v}"),
                ));
            }
        }
        validate_dabs(&st.dabs, sf)?;
    }
    Ok(())
}

/// Refuse more than [`BrushStrokes::MAX_DABS`] dabs, by `field`.
pub(crate) fn check_dab_count(total: usize, field: &str) -> Result<(), PixlError> {
    if total > BrushStrokes::MAX_DABS {
        return Err(PixlError::invalid(
            field,
            format!(
                "at most {} dabs across every stroke, got {total} — a brush this dense belongs in a raster mask",
                BrushStrokes::MAX_DABS
            ),
        ));
    }
    Ok(())
}

/// Each dab's own ranges, by `field.dabs[j]`.
pub(crate) fn validate_dabs(dabs: &[Dab], field: impl Display + Copy) -> Result<(), PixlError> {
    for (j, d) in dabs.iter().enumerate() {
        let df = format_args!("{field}.dabs[{j}]");
        for (name, v) in [("x", d.x), ("y", d.y)] {
            if !v.is_finite() || !(-1.0..=2.0).contains(&v) {
                return Err(PixlError::invalid(
                    &format!("{df}.{name}"),
                    format!("must be finite and within -1..=2 (fractions of the frame), got {v}"),
                ));
            }
        }
        if !d.radius.is_finite() || d.radius <= 0.0 || d.radius > 1.0 {
            return Err(PixlError::invalid(
                &format!("{df}.radius"),
                format!(
                    "must be finite, greater than 0 and at most 1, got {}",
                    d.radius
                ),
            ));
        }
        if !(0.0..=1.0).contains(&d.pressure) {
            return Err(PixlError::invalid(
                &format!("{df}.pressure"),
                format!("must be within 0..=1, got {}", d.pressure),
            ));
        }
    }
    Ok(())
}

/// A number held to a stated range, by `field`.
fn within(field: &str, v: f32, range: std::ops::RangeInclusive<f32>) -> Result<(), PixlError> {
    if range.contains(&v) {
        return Ok(());
    }
    Err(PixlError::invalid(
        field,
        format!(
            "must be finite and within {}..={}, got {v}",
            range.start(),
            range.end()
        ),
    ))
}

/// The pen's states at one stroke's dabs, by `field`: one a dab.
pub(crate) fn validate_pen_states(
    states: &[PenState],
    dabs: usize,
    field: &str,
) -> Result<(), PixlError> {
    if states.len() != dabs {
        return Err(PixlError::invalid(
            field,
            format!("must hold one state a dab: {dabs}, got {}", states.len()),
        ));
    }
    for (j, s) in states.iter().enumerate() {
        let at = |name: &str| format!("{field}[{j}].{name}");
        within(&at("tilt_degrees"), s.tilt_degrees, 0.0..=90.0)?;
        finite(at("azimuth_degrees"), s.azimuth_degrees)?;
        finite(at("rotation_degrees"), s.rotation_degrees)?;
        within(&at("speed"), s.speed, 0.0..=f32::MAX)?;
    }
    Ok(())
}

/// [`Pen`]'s ranges, and a state for each dab of `s`.
pub(crate) fn validate_pen(pen: &Pen, s: &BrushStrokes, field: &str) -> Result<(), PixlError> {
    let Pen::Stated { states, response } = pen else {
        return Ok(());
    };
    let field = format!("{field}.Stated");
    if states.len() != s.strokes.len() {
        return Err(PixlError::invalid(
            &format!("{field}.states"),
            format!(
                "must hold one row a stroke: {}, got {}",
                s.strokes.len(),
                states.len()
            ),
        ));
    }
    for (i, (row, st)) in states.iter().zip(&s.strokes).enumerate() {
        validate_pen_states(row, st.dabs.len(), &format!("{field}.states[{i}]"))?;
    }
    for (name, v, range) in [
        ("tilt_size", response.tilt_size, -1.0..=4.0),
        ("tilt_opacity", response.tilt_opacity, -1.0..=1.0),
        ("speed_size", response.speed_size, -1.0..=4.0),
        ("speed_opacity", response.speed_opacity, -1.0..=1.0),
        (
            "full_speed",
            response.full_speed,
            f32::MIN_POSITIVE..=f32::MAX,
        ),
    ] {
        within(&format!("{field}.response.{name}"), v, range)?;
    }
    Ok(())
}

/// [`PaintDynamics`] ranges, by field (`seed` is any `u32`).
pub(crate) fn validate_dynamics(d: &PaintDynamics, field: &str) -> Result<(), PixlError> {
    for (name, v) in [
        ("size_jitter", d.size_jitter),
        ("opacity_jitter", d.opacity_jitter),
    ] {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(PixlError::invalid(
                &format!("{field}.{name}"),
                format!("must be finite and within 0..=1, got {v}"),
            ));
        }
    }
    if !d.scatter.is_finite() || !(0.0..=0.5).contains(&d.scatter) {
        return Err(PixlError::invalid(
            &format!("{field}.scatter"),
            format!(
                "must be finite and within 0..=0.5 (a fraction of the frame's shorter side), got {}",
                d.scatter
            ),
        ));
    }
    Ok(())
}

/// A [`PaintTip`]'s numbers, by field; and a bitmap's strokes have no
/// softness, refused by `strokes`.
pub(crate) fn validate_tip(tip: &PaintTip, s: &BrushStrokes, field: &str) -> Result<(), PixlError> {
    let bitmap = match tip {
        PaintTip::Round => return Ok(()),
        PaintTip::Square { angle_degrees } | PaintTip::Flat { angle_degrees } => {
            return finite(format_args!("{field}.angle_degrees"), *angle_degrees);
        }
        PaintTip::Bitmap(bitmap) => bitmap,
    };
    finite(
        format_args!("{field}.Bitmap.angle_degrees"),
        bitmap.angle_degrees,
    )?;
    if let Some(g) = &bitmap.grain {
        within(
            &format!("{field}.Bitmap.grain.scale"),
            g.scale,
            0.01..=100.0,
        )?;
        within(&format!("{field}.Bitmap.grain.depth"), g.depth, 0.0..=1.0)?;
    }
    match s.strokes.iter().position(|st| st.softness != 0.0) {
        Some(i) => Err(PixlError::invalid(
            &format!("strokes.strokes[{i}].softness"),
            "must be 0 under a bitmap tip: the picture is the falloff",
        )),
        None => Ok(()),
    }
}

// ── Layer content ────────────────────────────────────────────────────────────

/// A layer's picture in layer space: straight-alpha RGBA, `origin` the
/// layer-space coordinates of its top-left corner (pixel centres at
/// `origin + i + 0.5`). An empty content (`width` 0) samples transparent.
pub(crate) struct Content {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) origin: [f64; 2],
    pub(crate) data: Vec<f32>,
}

impl Content {
    fn empty() -> Content {
        Content {
            width: 0,
            height: 0,
            origin: [0.0, 0.0],
            data: Vec::new(),
        }
    }

    fn is_empty(&self) -> bool {
        self.width == 0 || self.height == 0
    }

    /// The layer-space rectangle this content covers: `(x0, y0, x1, y1)`.
    pub(crate) fn rect(&self) -> [f64; 4] {
        [
            self.origin[0],
            self.origin[1],
            self.origin[0] + f64::from(self.width),
            self.origin[1] + f64::from(self.height),
        ]
    }
}

/// An image layer's picture as its file holds it, and what describes it: its
/// own description, else sRGB. An HDR picture is refused, and so is a profile
/// that is not of the pixels' colour model.
pub(crate) fn layer_picture(
    source: &RasterRef,
    bytes: &[u8],
    field: &str,
    cap: Cap<'_>,
) -> Result<(Image, Resolved), PixlError> {
    let at = format!("{field}.kind.source");
    let (img, source_field): (Image, String) =
        mask_run::decode_raster_image(source, bytes, &at, cap)?;
    let format = source.format_name();
    let resolved =
        crate::color::resolve(img.meta.icc.as_deref(), img.meta.cicp, ColourSpaceRef::Srgb);
    if resolved.is_hdr() {
        return Err(PixlError::unsupported(
            "hdr image layer",
            format!(
                "{source_field}: the picture is {}, and a layer is placed with 1.0 at the document's white — give it as an SDR {format}",
                resolved.describe()
            ),
        ));
    }
    cms::check_embedded(
        &resolved,
        resize::colour_channels(img.channels),
        &source_field,
        &format!(
            "an image layer takes no colour override — re-tag the {format} with convert's colour: ColourPolicy::Assign {{ to }} and send that"
        ),
    )?;
    Ok((img, resolved))
}

/// An image layer's content: the picture read, resolved and linearised
/// exactly as an overlay's is (see `overlay::plan_one`), at its own size.
pub(crate) fn image_content(
    source: &RasterRef,
    field: &str,
    ctx: &RunCtx<'_>,
) -> Result<Content, PixlError> {
    content_of(source, &mask_run::raster_bytes(source)?, field, ctx)
}

/// A pattern's tile: its [`image_content`], read once for the render cache.
pub(crate) fn tile_content(
    source: &RasterRef,
    field: &str,
    ctx: &RunCtx<'_>,
) -> Result<Arc<Content>, PixlError> {
    let at = format!("{field}.kind.source");
    let size = |c: &Content| (c.width, c.height, c.data.len());
    read_once(source, "tile", &at, ctx, size, |bytes| {
        content_of(source, bytes, field, ctx)
    })
}

/// What `make` reads from `source`'s bytes: the render cache's, where it holds
/// it under the digest of those bytes, their format and `kind` (what else the
/// reading depends on), else made and kept. A kept picture is held to the
/// caller's limits by the field the decoder refuses it by (`at`). `size`: its
/// width, height and samples.
fn read_once<T: Any + Send + Sync>(
    source: &RasterRef,
    kind: &str,
    at: &str,
    ctx: &RunCtx<'_>,
    size: fn(&T) -> (u32, u32, usize),
    make: impl FnOnce(&[u8]) -> Result<T, PixlError>,
) -> Result<Arc<T>, PixlError> {
    let bytes = mask_run::raster_bytes(source)?;
    let kept = ctx.cache.map(|cache| {
        let mut h = Sha256::new();
        for part in ["read once", kind, source.format_name()] {
            h.update(part);
            h.update([0]);
        }
        h.update(&bytes);
        (cache, NodeKey(h.finalize().into()))
    });
    let held = kept.and_then(|(cache, key)| cache.state(&key)?.downcast::<T>().ok());
    if let Some(held) = held {
        let (width, height, _) = size(&held);
        let what = format!("{at}.{}", source.variant_name());
        ctx.cap.at(&what).check(width.into(), height.into())?;
        return Ok(held);
    }
    let made = Arc::new(make(&bytes)?);
    if let Some((cache, key)) = kept {
        let samples = size(&made).2;
        cache.put_state(key, made.clone(), samples * size_of::<f32>());
    }
    Ok(made)
}

fn content_of(
    source: &RasterRef,
    bytes: &[u8],
    field: &str,
    ctx: &RunCtx<'_>,
) -> Result<Content, PixlError> {
    let (img, resolved) = layer_picture(source, bytes, field, ctx.cap)?;
    let own = resize::colour_channels(img.channels);
    let threads = ctx.threads;
    let (colour_bytes, alpha) = resize::split_alpha(&img.data, img.channels, img.depth, threads);
    let n = img.width as usize * img.height as usize;
    let alpha = match alpha {
        Some(a) => resize::alpha_to_f32(&a, img.depth, threads),
        None => vec![1.0; n],
    };
    let profile = cms::source_profile(&resolved, own == 1)?;
    let known = match resolved.icc {
        Some(_) => None,
        None => resolved.space.clone(),
    };
    let mut colour = cms::to_linear_f32(
        &colour_bytes,
        own,
        img.depth,
        &profile,
        known.as_ref(),
        threads,
    )?;
    if own == 1 {
        colour = colour.iter().flat_map(|&v| [v, v, v]).collect();
    }
    let mut data = vec![0.0f32; n * 4];
    for (px, (rgb, &a)) in data
        .as_chunks_mut::<4>()
        .0
        .iter_mut()
        .zip(colour.as_chunks::<3>().0.iter().zip(&alpha))
    {
        px[0] = rgb[0];
        px[1] = rgb[1];
        px[2] = rgb[2];
        px[3] = a.clamp(0.0, 1.0);
    }
    Ok(Content {
        width: img.width,
        height: img.height,
        origin: [0.0, 0.0],
        data,
    })
}

/// The coverage of painted strokes over `ctx.rect` (the canvas when there is
/// none), one sample a pixel: the pen, then the dynamics, then the tip.
pub(crate) fn paint_coverage(
    strokes: &BrushStrokes,
    pen: &Pen,
    dynamics: &PaintDynamics,
    tip: &PaintTip,
    ctx: &RunCtx<'_>,
) -> Result<Vec<f32>, PixlError> {
    let plan = paint_plan(strokes, pen, dynamics, tip, ctx)?;
    let canvas = GraphRect::new(0, 0, ctx.width, ctx.height);
    let rect = ctx.rect.unwrap_or(canvas).intersect(canvas);
    let window = crate::graph::nodes::planes::window_of(canvas, rect);
    let mut cover = vec![0.0f32; rect.pixels()];
    plan.render(&window, &mut cover, ctx.threads);
    Ok(cover)
}

/// Painted strokes placed on the canvas. Refused by `strokes` when they cover
/// too much and by `tip` when its pictures cannot be read.
pub(crate) fn paint_plan(
    strokes: &BrushStrokes,
    pen: &Pen,
    dynamics: &PaintDynamics,
    tip: &PaintTip,
    ctx: &RunCtx<'_>,
) -> Result<StrokePlan, PixlError> {
    let (strokes, turns) = paint_dabs(strokes, pen, dynamics, tip, (ctx.width, ctx.height));
    mask_stroke::plan(
        &strokes,
        "strokes",
        ctx.width,
        ctx.height,
        Brush {
            stamp: read_tip(tip, ctx)?,
            turns: Turns::PerDab(turns),
        },
    )
}

/// The dabs as they are laid on a `width × height` frame (the pen, then the
/// dynamics), and the way the tip faces at each, by stroke then dab.
fn paint_dabs(
    strokes: &BrushStrokes,
    pen: &Pen,
    dynamics: &PaintDynamics,
    tip: &PaintTip,
    (width, height): (u32, u32),
) -> (BrushStrokes, Vec<Vec<[f64; 2]>>) {
    let mut index = 0;
    let (strokes, turns) = strokes
        .strokes
        .iter()
        .enumerate()
        .map(|(i, st)| {
            let first = index;
            index += st.dabs.len() as u64;
            let (dabs, turns) = (0..st.dabs.len())
                .map(|k| {
                    let (dab, turn) = pen_dab(
                        &st.dabs,
                        k,
                        &pen.at(i, k),
                        tip.angle_degrees(),
                        (width, height),
                    );
                    let dab = jittered(&dab, first + k as u64, dynamics, width, height);
                    (dab, turn)
                })
                .unzip();
            (
                BrushStroke {
                    dabs,
                    softness: st.softness,
                    flow: st.flow,
                },
                turns,
            )
        })
        .unzip();
    (BrushStrokes { strokes }, turns)
}

// ── Paint dynamics, tips, pickup and pattern painting ────────────────────────
//
// The paint kinds' section. Coverage is `mask_stroke`'s plan under every tip;
// the pickup model lays the same segments down in order, so every value is a
// function of its inputs alone at any thread count.

impl PaintTip {
    /// The angle it faces before the pen turns it, degrees.
    pub(crate) fn angle_degrees(&self) -> f32 {
        match self {
            PaintTip::Round => 0.0,
            PaintTip::Square { angle_degrees } | PaintTip::Flat { angle_degrees } => *angle_degrees,
            PaintTip::Bitmap(b) => b.angle_degrees,
        }
    }
}

impl Pen {
    /// The state at dab `k` of stroke `i` and what it does (validated: there
    /// is one).
    pub(crate) fn at(&self, i: usize, k: usize) -> Option<(PenState, PenResponse)> {
        match self {
            Pen::Unstated => None,
            Pen::Stated { states, response } => Some((states[i][k], *response)),
        }
    }
}

/// Dab `k` of a stroke after [`PenResponse`], and the way its tip faces.
pub(crate) fn pen_dab(
    dabs: &[Dab],
    k: usize,
    pen: &Option<(PenState, PenResponse)>,
    angle_degrees: f32,
    frame: (u32, u32),
) -> (Dab, [f64; 2]) {
    let faced = |degrees: f64| {
        let (sin, cos) = (f64::from(angle_degrees) + degrees).to_radians().sin_cos();
        [cos, sin]
    };
    let Some((state, r)) = pen else {
        return (dabs[k], faced(0.0));
    };
    let tilt = state.tilt_degrees / 90.0;
    let speed = (state.speed / r.full_speed).min(1.0);
    let size = (1.0 + r.tilt_size * tilt) * (1.0 + r.speed_size * speed);
    let opacity = (1.0 + r.tilt_opacity * tilt) * (1.0 + r.speed_opacity * speed);
    let turn = match r.turn {
        TipTurn::Fixed => 0.0,
        TipTurn::Azimuth => f64::from(state.azimuth_degrees),
        TipTurn::Rotation => f64::from(state.rotation_degrees),
        TipTurn::Travel => {
            let (from, to) = (k.saturating_sub(1), k.max(1).min(dabs.len() - 1));
            let along = |a: f32, b: f32, side: u32| (f64::from(b) - f64::from(a)) * f64::from(side);
            along(dabs[from].y, dabs[to].y, frame.1)
                .atan2(along(dabs[from].x, dabs[to].x, frame.0))
                .to_degrees()
        }
    };
    let dab = Dab {
        radius: dabs[k].radius * size.max(1.0 / 1024.0),
        pressure: (dabs[k].pressure * opacity).clamp(0.0, 1.0),
        ..dabs[k]
    };
    (dab, faced(turn))
}

/// A tip with its pictures read, by `tip.Bitmap`.
pub(crate) fn read_tip(tip: &PaintTip, ctx: &RunCtx<'_>) -> Result<Stamp, PixlError> {
    let decode = |source: &RasterRef,
                  bytes: &[u8],
                  ink: TipInk,
                  field: &str|
     -> Result<Texture, PixlError> {
        let (img, at) = mask_run::decode_raster_image(source, bytes, field, ctx.cap)?;
        let (grey, alpha) = resize::split_alpha(&img.data, img.channels, img.depth, ctx.threads);
        let samples = match ink {
            TipInk::Alpha => alpha.ok_or_else(|| {
                PixlError::invalid(&at, "the picture has no alpha channel to take the ink from")
            })?,
            TipInk::Light | TipInk::Dark => {
                if resize::colour_channels(img.channels) != 1 {
                    return Err(PixlError::invalid(
                        &at,
                        "the picture is in colour; ink is read from a grey one",
                    ));
                }
                grey.into_owned()
            }
        };
        let mut data = resize::alpha_to_f32(&samples, img.depth, ctx.threads);
        match ink {
            TipInk::Alpha | TipInk::Light => {}
            TipInk::Dark => data.iter_mut().for_each(|v| *v = 1.0 - *v),
        }
        Ok(Texture {
            width: img.width,
            height: img.height,
            data,
        })
    };
    let read = |source: &RasterRef, ink: TipInk, field: &str| {
        let size = |t: &Texture| (t.width, t.height, t.data.len());
        let kind = format!("tip.{ink:?}");
        read_once(source, &kind, field, ctx, size, |bytes| {
            decode(source, bytes, ink, field)
        })
    };
    Ok(match tip {
        PaintTip::Round => Stamp::Round,
        PaintTip::Square { .. } => Stamp::Square,
        PaintTip::Flat { .. } => Stamp::Flat,
        PaintTip::Bitmap(b) => Stamp::Bitmap {
            mask: read(&b.source, b.ink, "tip.Bitmap.source")?,
            grain: match &b.grain {
                Some(g) => Some(Grain {
                    texture: read(&g.source, g.ink, "tip.Bitmap.grain.source")?,
                    scale: f64::from(g.scale),
                    depth: f64::from(g.depth),
                }),
                None => None,
            },
        },
    })
}

/// Streams of [`paint_hash01`], PhotoCraft's `rng.rs` numbering.
const PAINT_STREAM_SIZE: u64 = 1;
const PAINT_STREAM_SCATTER_X: u64 = 6;
const PAINT_STREAM_SCATTER_Y: u64 = 7;
const PAINT_STREAM_OPACITY: u64 = 9;

/// `hash01(seed, index, stream)` in `0..1`: the SplitMix64 finaliser
/// `color::grade::dissolve_fraction` runs on a key mixing the seed (high
/// half), the dab index and the stream under odd multipliers — the
/// engine's pattern, PhotoCraft `rng.rs`'s shape. A pure function of its
/// inputs, so a dab's jitter never depends on threading or chunking.
fn paint_hash01(seed: u32, index: u64, stream: u64) -> f32 {
    let key = (u64::from(seed) << 32)
        ^ index.wrapping_mul(0xD1B5_4A32_D192_ED03)
        ^ stream.wrapping_mul(0x8CB9_2BA7_2F3D_8DD7);
    crate::color::grade::dissolve_fraction(key)
}

/// Dab `i` (counted across every stroke, in order) under [`PaintDynamics`]:
/// see its docs for the formulas. Identity dynamics return the dab bit for
/// bit.
pub(crate) fn jittered(
    d: &Dab,
    i: u64,
    dynamics: &PaintDynamics,
    frame_width: u32,
    frame_height: u32,
) -> Dab {
    let shorter = frame_width.min(frame_height) as f32;
    let size_factor = (1.0
        + (paint_hash01(dynamics.seed, i, PAINT_STREAM_SIZE) - 0.5) * 2.0 * dynamics.size_jitter)
        .max(1.0 / 1024.0);
    let pressure_factor = 1.0
        + (paint_hash01(dynamics.seed, i, PAINT_STREAM_OPACITY) - 0.5)
            * 2.0
            * dynamics.opacity_jitter;
    // Uniform disc of radius scatter × shorter side: angle from one hash,
    // radius from √(another).
    let angle = paint_hash01(dynamics.seed, i, PAINT_STREAM_SCATTER_X) * 2.0 * std::f32::consts::PI;
    let disc =
        dynamics.scatter * shorter * paint_hash01(dynamics.seed, i, PAINT_STREAM_SCATTER_Y).sqrt();
    Dab {
        x: d.x + disc * angle.cos() / frame_width as f32,
        y: d.y + disc * angle.sin() / frame_height as f32,
        radius: d.radius * size_factor,
        pressure: (d.pressure * pressure_factor).clamp(0.0, 1.0),
    }
}

/// The pixel box `segment` can reach under `stamp`, cut to `rect`.
pub(crate) fn segment_box(segment: &Segment, stamp: &Stamp, rect: GraphRect) -> GraphRect {
    let (x0, y0, x1, y1) = segment.reach(stamp);
    GraphRect::around(x0, y0, x1, y1).intersect(rect)
}

/// The document-clipped pixel rectangle `strokes` can reach: dab centres
/// (frame fractions) grown by `extent × radius + past`, both fractions of the
/// shorter side.
/// `None` when no dab reaches the document.
pub(crate) fn strokes_window(
    strokes: &BrushStrokes,
    width: u32,
    height: u32,
    [extent, past]: [f64; 2],
) -> Option<MaskBounds> {
    let shorter = f64::from(width.min(height));
    let mut lo = [f64::INFINITY; 2];
    let mut hi = [f64::NEG_INFINITY; 2];
    for st in &strokes.strokes {
        for d in &st.dabs {
            let (cx, cy) = (
                f64::from(d.x) * f64::from(width),
                f64::from(d.y) * f64::from(height),
            );
            let r = (f64::from(d.radius) * extent + past) * shorter;
            lo[0] = lo[0].min(cx - r);
            lo[1] = lo[1].min(cy - r);
            hi[0] = hi[0].max(cx + r);
            hi[1] = hi[1].max(cy + r);
        }
    }
    // Clipped to the document rectangle in layer space (module docs).
    let x0 = lo[0].floor().max(0.0) as u32;
    let y0 = lo[1].floor().max(0.0) as u32;
    let x1 = hi[0].ceil().min(f64::from(width)) as u32;
    let y1 = hi[1].ceil().min(f64::from(height)) as u32;
    (x1 > x0 && y1 > y0).then_some(MaskBounds {
        x: x0,
        y: y0,
        width: x1 - x0,
        height: y1 - y0,
    })
}

/// The pixels [`backdrop_at`] can sample for `strokes`: every dab's
/// edge-clamped bilinear neighbours, unioned, on the canvas grid. A dab
/// off the canvas (fractions `-1..=2`) samples the canvas edge pixel it
/// clamps to, so its footprint is that pixel — never the dab's own place.
/// Empty when a stroke has no dab (validation refuses those first).
pub(crate) fn pickup_sample_rect(strokes: &BrushStrokes, width: u32, height: u32) -> GraphRect {
    let mut rect = GraphRect::new(0, 0, 0, 0);
    if width == 0 || height == 0 {
        return rect;
    }
    let neighbours = |p: f64, side: u32| -> (i64, i64) {
        let f = (p - 0.5).clamp(0.0, f64::from(side) - 1.0);
        let lo = f.floor() as i64;
        (lo, (lo + 1).min(i64::from(side) - 1))
    };
    for st in &strokes.strokes {
        for d in &st.dabs {
            let (x0, x1) = neighbours(f64::from(d.x) * f64::from(width), width);
            let (y0, y1) = neighbours(f64::from(d.y) * f64::from(height), height);
            rect = rect.union(GraphRect::span(x0, y0, x1 + 1, y1 + 1));
        }
    }
    rect
}

/// Round-tip coverage of `strokes` over its window, for the kinds that
/// read coverage off the plan (`Erase`, `PatternPaint`): `None` when the
/// strokes reach no document pixel.
pub(crate) fn round_coverage(
    strokes: &BrushStrokes,
    kind_field: &str,
    ctx: &RunCtx<'_>,
) -> Result<Option<(MaskBounds, Vec<f32>)>, PixlError> {
    let Some(rect) = strokes_window(strokes, ctx.width, ctx.height, [1.0, 0.0]) else {
        return Ok(None);
    };
    let plan = mask_stroke::plan(strokes, kind_field, ctx.width, ctx.height, Brush::ROUND)?;
    let window = Window {
        frame_width: ctx.width,
        frame_height: ctx.height,
        x: rect.x,
        y: rect.y,
        width: rect.width,
        height: rect.height,
    };
    let mut cover = vec![0.0f32; rect.width as usize * rect.height as usize];
    plan.render(&window, &mut cover, ctx.threads);
    Ok(Some((rect, cover)))
}

/// The backdrop's colour at frame point `(cx, cy)` (pixels, pixel
/// centres at `i + 0.5`), bilinear over the canvas-edge-clamped
/// neighbours — the pickup sample of the Smudge/Mixer model. `backdrop`
/// covers `rect` (the input's own rectangle, origin included); a neighbour
/// outside it samples `0`, which the pickup footprint reach keeps from
/// happening for a dab sample. Where `rect` is the canvas this is the
/// old cut-to-canvas sample, unchanged.
pub(crate) fn backdrop_at(
    backdrop: &[f32],
    rect: GraphRect,
    width: u32,
    height: u32,
    cx: f64,
    cy: f64,
) -> [f32; 3] {
    if width == 0 || height == 0 || rect.is_empty() {
        return [0.0; 3];
    }
    let fx = (cx - 0.5).clamp(0.0, f64::from(width) - 1.0);
    let fy = (cy - 0.5).clamp(0.0, f64::from(height) - 1.0);
    let (x0, y0) = (fx.floor() as i64, fy.floor() as i64);
    let (x1, y1) = (
        (x0 + 1).min(i64::from(width) - 1),
        (y0 + 1).min(i64::from(height) - 1),
    );
    let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
    let at = |x: i64, y: i64| {
        let (lx, ly) = (x - rect.x, y - rect.y);
        if lx < 0 || ly < 0 || lx >= i64::from(rect.width) || ly >= i64::from(rect.height) {
            return [0.0f32; 3];
        }
        let k = (ly as usize * rect.width as usize + lx as usize) * 3;
        [backdrop[k], backdrop[k + 1], backdrop[k + 2]]
    };
    let (c00, c10, c01, c11) = (at(x0, y0), at(x1, y0), at(x0, y1), at(x1, y1));
    [0, 1, 2].map(|i| {
        let top = f64::from(c00[i]) + tx * (f64::from(c10[i]) - f64::from(c00[i]));
        let bot = f64::from(c01[i]) + tx * (f64::from(c11[i]) - f64::from(c01[i]));
        (top + ty * (bot - top)) as f32
    })
}

/// Where a pickup stroke's colour starts: the backdrop at its first dab
/// (Smudge) or the loaded paint colour (Mixer).
#[derive(Debug, Clone, Copy)]
pub(crate) enum PickupInit {
    Backdrop,
    Colour([f32; 3]),
}

/// The canvas a pickup reads: its size and the backdrop's colour (three
/// samples a pixel) on `rect`.
#[derive(Clone, Copy)]
pub(crate) struct PickupCanvas<'a> {
    pub(crate) width: u32,
    pub(crate) height: u32,
    pub(crate) backdrop: &'a [f32],
    pub(crate) rect: GraphRect,
}

impl PickupCanvas<'_> {
    fn at(&self, p: (f64, f64)) -> [f32; 3] {
        backdrop_at(self.backdrop, self.rect, self.width, self.height, p.0, p.1)
    }
}

/// The colour a stroke carries along the pickup model stated on
/// [`DocumentLayerKind::Smudge`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct Pickup {
    pub(crate) colour: [f32; 3],
    pub(crate) rate: f32,
}

impl Pickup {
    /// What it carries where the stroke starts, frame point `p`.
    pub(crate) fn start(init: PickupInit, rate: f32, p: (f64, f64), canvas: PickupCanvas) -> Self {
        Pickup {
            colour: match init {
                PickupInit::Backdrop => canvas.at(p),
                PickupInit::Colour(c) => c,
            },
            rate,
        }
    }

    /// Past `segment`: moved toward the backdrop at its end dab by `rate`.
    pub(crate) fn pass(&mut self, segment: &Segment, canvas: PickupCanvas) {
        let end = canvas.at((segment.a.0 + segment.d.0, segment.a.1 + segment.d.1));
        for (c, end) in self.colour.iter_mut().zip(end) {
            *c = (f64::from(*c) + f64::from(self.rate) * (f64::from(end) - f64::from(*c))) as f32;
        }
    }
}

/// A segment and what it lays down.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Laid {
    pub(crate) segment: Segment,
    pub(crate) colour: [f32; 3],
    pub(crate) flow: f64,
    pub(crate) softness: f64,
}

impl Laid {
    /// Source-over straight RGBA `px` at the pixel centre `(x, y)`, at the
    /// segment's coverage times its flow.
    #[inline]
    pub(crate) fn over(&self, px: &mut [f32], x: f64, y: f64) {
        let cov = self.flow * self.segment.at(x, y, self.softness, &Stamp::Round);
        let a_old = f64::from(px[3]);
        let a_new = cov + a_old * (1.0 - cov);
        if cov <= 0.0 || a_new <= 0.0 {
            return;
        }
        for (v, c) in px.iter_mut().zip(self.colour) {
            *v = ((f64::from(c) * cov + f64::from(*v) * a_old * (1.0 - cov)) / a_new) as f32;
        }
        px[3] = a_new as f32;
    }

    /// Laid over `data`, straight RGBA on `rect`.
    pub(crate) fn lay(&self, data: &mut [f32], rect: GraphRect) {
        let b = segment_box(&self.segment, &Stamp::Round, rect);
        for y in b.y..b.bottom() {
            for x in b.x..b.right() {
                let k = (y - rect.y) as usize * rect.width as usize + (x - rect.x) as usize;
                self.over(&mut data[k * 4..k * 4 + 4], x as f64 + 0.5, y as f64 + 0.5);
            }
        }
    }
}

/// A stroke's dabs in frame pixels, under a round tip.
pub(crate) fn placed_round(dabs: &[Dab], width: u32, height: u32) -> Vec<Placed> {
    dabs.iter()
        .map(|d| Placed::of(d, [1.0, 0.0], width, height))
        .collect()
}

/// Every segment of `strokes` with the colour it lays down, in order. Each
/// depends on the one before, wherever it lies.
pub(crate) fn pickup_segments(
    strokes: &BrushStrokes,
    init: PickupInit,
    rate: f32,
    canvas: PickupCanvas,
) -> Vec<Laid> {
    let mut laid = Vec::new();
    for st in &strokes.strokes {
        let placed = placed_round(&st.dabs, canvas.width, canvas.height);
        let mut pickup = Pickup::start(init, rate, placed[0].at, canvas);
        for (i, j) in Stamp::Round.pairs(0, placed.len()) {
            let segment = Segment::between(&placed[i], &placed[j]);
            laid.push(Laid {
                segment,
                colour: pickup.colour,
                flow: f64::from(st.flow),
                softness: f64::from(st.softness),
            });
            pickup.pass(&segment, canvas);
        }
    }
    laid
}

/// Smudge/Mixer content: the pickup model stated on
/// [`DocumentLayerKind::Smudge`], straight RGBA on `rect` of the canvas.
/// Segments paint in order (source-over at the segment's coverage × flow),
/// so later ones lay their evolved pickup over earlier ones.
pub(crate) fn stroke_pickup_content(
    strokes: &BrushStrokes,
    init: PickupInit,
    rate: f32,
    canvas: PickupCanvas,
    rect: GraphRect,
    (cancel, field): (crate::cancel::Cancel, &str),
) -> Result<Vec<f32>, PixlError> {
    let mut data = vec![0.0f32; rect.pixels() * 4];
    for laid in pickup_segments(strokes, init, rate, canvas) {
        cancel.check(field)?;
        laid.lay(&mut data, rect);
    }
    Ok(data)
}

/// A pickup's strokes, valid and within the cover a stroke plan is held to
/// ([`BrushStrokes::MAX_COVER`]): its segments are laid one by one.
pub(crate) fn validate_pickup(
    strokes: &BrushStrokes,
    [width, height]: [u32; 2],
) -> Result<(), PixlError> {
    validate_strokes(strokes, "strokes")?;
    mask_stroke::plan(strokes, "strokes", width, height, Brush::ROUND).map(drop)
}

/// PatternPaint content: the tile resolved exactly as a
/// [`VectorPaint::Pattern`]'s is (the same `ResolvedPaint` sampler),
/// sampled at document pixel centres, clipped by the strokes' round
/// coverage — texel alpha multiplies coverage into the content alpha.
pub(crate) fn pattern_paint_content(
    source: &RasterRef,
    strokes: &BrushStrokes,
    scale: f32,
    field: &str,
    ctx: &RunCtx<'_>,
) -> Result<Content, PixlError> {
    let Some((rect, cover)) = round_coverage(strokes, &format!("{field}.kind"), ctx)? else {
        return Ok(Content::empty());
    };
    let pattern = ResolvedPaint::Pattern {
        tile: tile_content(source, field, ctx)?,
        scale: [f64::from(scale), f64::from(scale)],
    };
    let mut data = vec![0.0f32; cover.len() * 4];
    let rw = rect.width as usize;
    for (i, px) in data.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let x = rect.x as usize + i % rw;
        let y = rect.y as usize + i / rw;
        let texel = pattern.at([x as f64 + 0.5, y as f64 + 0.5]);
        px[0] = texel[0];
        px[1] = texel[1];
        px[2] = texel[2];
        px[3] = cover[i] * texel[3];
    }
    Ok(Content {
        width: rect.width,
        height: rect.height,
        origin: [f64::from(rect.x), f64::from(rect.y)],
        data,
    })
}

// ── Vector rasterisation ─────────────────────────────────────────────────────

/// One subpath, flattened: polyline points in f64 (no repeated closing
/// point; a closed loop wraps to its first point).
#[derive(Debug, Clone)]
pub(crate) struct Flat {
    pub(crate) pts: Vec<[f64; 2]>,
    pub(crate) closed: bool,
    pub(crate) op: PathOp,
    /// The box of `pts`.
    pub(crate) bounds: Bounds,
}

/// A box by its least and greatest corner, in canvas pixels.
pub(crate) type Bounds = [[f64; 2]; 2];

/// The box of no point: a union with it changes nothing.
pub(crate) const NOWHERE: Bounds = [[f64::INFINITY; 2], [f64::NEG_INFINITY; 2]];

/// The box of a point that is no number: it may lie anywhere.
const ANYWHERE: Bounds = [[f64::NEG_INFINITY; 2], [f64::INFINITY; 2]];

/// The box holding both.
pub(crate) fn union([a, b]: Bounds, [c, d]: Bounds) -> Bounds {
    [
        [a[0].min(c[0]), a[1].min(c[1])],
        [b[0].max(d[0]), b[1].max(d[1])],
    ]
}

/// `bounds` holding `p` too.
fn boxed(bounds: Bounds, p: [f64; 2]) -> Bounds {
    let finite = p[0].is_finite() && p[1].is_finite();
    union(bounds, if finite { [p, p] } else { ANYWHERE })
}

/// The control points of each segment of a subpath.
fn cubics(sp: &Subpath) -> impl Iterator<Item = [[f64; 2]; 4]> + '_ {
    let n = sp.knots.len();
    let segments = if sp.closed { n } else { n.saturating_sub(1) };
    let pt = |p: [f32; 2]| [f64::from(p[0]), f64::from(p[1])];
    (0..segments).map(move |s| {
        let (a, b) = (&sp.knots[s % n], &sp.knots[(s + 1) % n]);
        [pt(a.anchor), pt(a.out_ctrl), pt(b.in_ctrl), pt(b.anchor)]
    })
}

/// How many chords a segment is flattened into: one where its handles lie on
/// its ends, which makes it straight.
fn chords([p0, c1, c2, p1]: [[f64; 2]; 4]) -> usize {
    if c1 == p0 && c2 == p1 {
        return 1;
    }
    let half =
        |side: fn([f64; 2], [f64; 2]) -> f64| (side(p0, c1) + side(c1, c2) + side(c2, p1)) / 2.0;
    // The square root of the squares is within a few units in the last place of
    // `dist`, and quicker: its count is `dist`'s but next to a whole number,
    // and there (or where it is no number) `dist` is asked.
    let near = half(|a, b| {
        let [x, y] = [a[0] - b[0], a[1] - b[1]];
        (x * x + y * y).sqrt()
    });
    let clear = (near - near.round()).abs() > near * 1e-12;
    let half = if clear { near } else { half(dist) };
    (half.ceil() as i64).clamp(1, MOST_CHORDS as i64) as usize
}

/// The most chords a segment is flattened into.
const MOST_CHORDS: usize = 64;

/// What the point `k` of `steps` chords takes of each of a cubic's four control
/// points: those of one chord, then of two, and so on, those of `steps`
/// beginning at `steps (steps − 1) / 2`. Each is the product the Bernstein
/// formula made from the left before it met the point (`3.0 * u * u * t` is
/// `((3.0 * u) * u) * t`, and `* p` comes last), so a point is the same bits.
static CHORD_WEIGHTS: LazyLock<Vec<[f64; 4]>> = LazyLock::new(|| {
    (1..=MOST_CHORDS)
        .flat_map(|steps| {
            (1..=steps).map(move |k| {
                let t = k as f64 / steps as f64;
                let u = 1.0 - t;
                [u * u * u, 3.0 * u * u * t, 3.0 * u * t * t, t * t * t]
            })
        })
        .collect()
});

/// The most points [`flatten`] makes of a subpath.
fn flat_points(sp: &Subpath) -> usize {
    cubics(sp).map(chords).sum::<usize>() + 1
}

/// The most bytes [`flatten`] holds of `path`, told without making it.
pub(crate) fn outline_bytes(path: &VectorPath) -> usize {
    path.subpaths
        .iter()
        .map(|s| size_of::<Flat>() + flat_points(s) * size_of::<[f64; 2]>())
        .sum()
}

/// Every subpath of `path` as a polyline: a straight segment whole, any other
/// cubic cut into chords of about two pixels, 1 to 64 of them. A [`crate::graph::Geometry`] keeps it.
pub(crate) fn flatten(path: &VectorPath) -> Vec<Flat> {
    let weights = CHORD_WEIGHTS.as_slice();
    // Each segment's chords, counted once: for the room, then for the points.
    let mut counts = Vec::new();
    path.subpaths
        .iter()
        .enumerate()
        .map(|(i, sp)| {
            counts.clear();
            counts.extend(cubics(sp).map(chords));
            let mut pts: Vec<[f64; 2]> = Vec::with_capacity(counts.iter().sum::<usize>() + 1);
            // The box of every point but the last made, which a closed loop
            // may yet drop.
            let mut bounds = NOWHERE;
            for ([p0, c1, c2, p1], &steps) in cubics(sp).zip(&counts) {
                if pts.is_empty() {
                    pts.push(p0);
                }
                for &[a, b, c, d] in &weights[steps * (steps - 1) / 2..][..steps] {
                    if let Some(&made) = pts.last() {
                        bounds = boxed(bounds, made);
                    }
                    pts.push([
                        a * p0[0] + b * c1[0] + c * c2[0] + d * p1[0],
                        a * p0[1] + b * c1[1] + c * c2[1] + d * p1[1],
                    ]);
                }
            }
            if let Some(&last) = pts.last() {
                let first = pts[0];
                if sp.closed
                    && pts.len() > 1
                    && (last[0] - first[0]).abs() < 1e-12
                    && (last[1] - first[1]).abs() < 1e-12
                {
                    // The point before it is in the box already.
                    pts.pop();
                } else {
                    bounds = boxed(bounds, last);
                }
            }
            Flat {
                pts,
                closed: sp.closed,
                op: Subpath::effective_op(path, i),
                bounds,
            }
        })
        .collect()
}

pub(crate) fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

/// Distance from `p` to segment `a–b`, and the clamped parameter of the
/// closest point.
pub(crate) fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> (f64, f64) {
    let d = [b[0] - a[0], b[1] - a[1]];
    let dd = d[0] * d[0] + d[1] * d[1];
    let t = if dd <= 0.0 {
        0.0
    } else {
        (((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / dd).clamp(0.0, 1.0)
    };
    (dist(p, [a[0] + t * d[0], a[1] + t * d[1]]), t)
}

/// Whether the segment `a–b` crosses the ray from `p` towards +x.
pub(crate) fn crosses(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> bool {
    (a[1] > p[1]) != (b[1] > p[1]) && a[0] + (p[1] - a[1]) * (b[0] - a[0]) / (b[1] - a[1]) > p[0]
}

/// What the segment `a–b` adds to the winding number around `p`.
pub(crate) fn winds(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> i32 {
    let cross = (b[0] - a[0]) * (p[1] - a[1]) - (p[0] - a[0]) * (b[1] - a[1]);
    if a[1] <= p[1] {
        i32::from(b[1] > p[1] && cross > 0.0)
    } else if b[1] <= p[1] && cross < 0.0 {
        -1
    } else {
        0
    }
}

/// Winding number of `p` around the closed loop.
pub(crate) fn loop_winding(p: [f64; 2], pts: &[[f64; 2]]) -> i32 {
    let n = pts.len();
    (0..n).map(|i| winds(p, pts[i], pts[(i + 1) % n])).sum()
}

/// The path's components: ranges of subpath indices split at every subpath
/// that is not `Join` (the first always starts a component).
pub(crate) fn components(flats: &[Flat]) -> impl Iterator<Item = std::ops::Range<usize>> + '_ {
    let mut end = 0;
    flats
        .chunk_by(|_, f| f.op == PathOp::Join)
        .map(move |part| {
            let from = end;
            end += part.len();
            from..end
        })
}

/// The units a winding averaged over a pixel is summed in: this many to one.
/// Whole numbers, so that the sum is the same in whatever order the segments
/// come, and a pixel's coverage is the same from any list of them.
const WINDING_ONE: f64 = 4_294_967_296.0;

/// `v` windings in [`winding_area`]'s units.
pub(crate) fn winding_units(v: f64) -> i64 {
    (v * WINDING_ONE).round() as i64
}

/// How far down the rows of the pixel of half sides `half` round `p` the height
/// `y` lies, 0 at its top or above and 1 at its foot or below.
pub(crate) fn row_share(p: [f64; 2], half: [f64; 2], y: f64) -> f64 {
    ((y - (p[1] - half[1])) / (2.0 * half[1])).clamp(0.0, 1.0)
}

/// What the segment `a–b` adds to the winding averaged over the pixel of half
/// sides `half` round `p`, in [`winding_units`]: the rows of the pixel it
/// crosses (negative going up the picture, as [`winds`] counts), each for the
/// share of the pixel to its left. A segment wholly left of the pixel adds
/// nothing and one wholly right of it adds its rows whole, exactly.
pub(crate) fn winding_area(p: [f64; 2], half: [f64; 2], a: [f64; 2], b: [f64; 2]) -> i64 {
    Crossing::of(p, half, a, b).map_or(0, |c| c.at(p[0] - half[0], 2.0 * half[0]))
}

/// The part of [`winding_area`] that is one for a whole row of pixels: nothing
/// of it reads the pixel's place across.
pub(crate) struct Crossing {
    /// The rows of the pixel it crosses, as shares down it, in its direction.
    share: [f64; 2],
    /// Where it is at those rows, in canvas pixels, the lesser first.
    pub(crate) x: [f64; 2],
    /// What it adds to a pixel wholly left of it.
    pub(crate) whole: i64,
}

impl Crossing {
    /// `None` where `a–b` crosses no row of the pixel; of `p` and `half` the
    /// height alone is read.
    pub(crate) fn of(p: [f64; 2], half: [f64; 2], a: [f64; 2], b: [f64; 2]) -> Option<Crossing> {
        let [from, to] = [a[1], b[1]].map(|y| row_share(p, half, y));
        if from == to {
            return None;
        }
        let across = |share: f64| {
            let y = p[1] - half[1] + share * 2.0 * half[1];
            let t = ((y - a[1]) / (b[1] - a[1])).clamp(0.0, 1.0);
            a[0] + t * (b[0] - a[0])
        };
        let (u, v) = (across(from), across(to));
        Some(Crossing {
            share: [from, to],
            x: [u.min(v), u.max(v)],
            whole: winding_units(to) - winding_units(from),
        })
    }

    /// What it adds to the pixel whose left side is at `left`, `width` canvas
    /// pixels wide.
    #[inline]
    pub(crate) fn at(&self, left: f64, width: f64) -> i64 {
        // In pixel widths from the pixel's left side.
        let [lo, hi] = self.x.map(|x| (x - left) / width);
        if hi <= 0.0 {
            0
        } else if lo >= 1.0 {
            self.whole
        } else {
            // The mean over lo..=hi of the share of the pixel left of it,
            // `clamp(u, 0, 1)`: its part inside the pixel, then its part past
            // it.
            let (c, d) = (lo.clamp(0.0, 1.0), hi.clamp(0.0, 1.0));
            let mean = if hi > lo {
                ((d - c) * (c + d) / 2.0 + (hi - lo.max(1.0)).max(0.0)) / (hi - lo)
            } else {
                c
            };
            let [from, to] = self.share;
            winding_units((to - from) * mean)
        }
    }
}

/// A coverage within this of none or of all is none or all: below a 16-bit
/// step, and above what the device's f32 can tell apart, so that both devices
/// paint the same pixels.
pub(crate) const LEAST_COVER: f64 = 1.0 / 65536.0;

/// `cover` with [`LEAST_COVER`] held.
pub(crate) fn snapped(cover: f64) -> f64 {
    if cover < LEAST_COVER {
        0.0
    } else if cover > 1.0 - LEAST_COVER {
        1.0
    } else {
        cover
    }
}

/// The coverage of a pixel whose averaged winding is `winding`
/// ([`winding_units`]): non-zero `min(|a|, 1)`, even-odd `a` folded into 0..=1.
/// The area covered where the outline does not overlap itself inside the
/// pixel; where it does, windings average before the rule reads them, so
/// opposite turns cancel and a doubled one folds back.
pub(crate) fn winding_cover(winding: i64, rule: FillRule) -> f64 {
    let a = winding as f64 / WINDING_ONE;
    snapped(match rule {
        FillRule::NonZero => a.abs().min(1.0),
        FillRule::EvenOdd => (a - 2.0 * (a / 2.0).round()).abs(),
    })
}

/// The area of the pixel of half sides `half` round the canvas point `p` that
/// `flats` fill: each component's closed subpaths wound together
/// ([`winding_cover`]), folded in order by its head subpath's effective op,
/// then inverted if asked. The definition `vector_tiles::Fill` is held to.
#[cfg(test)]
pub(crate) fn fill_coverage(
    p: [f64; 2],
    half: [f64; 2],
    flats: &[Flat],
    rule: FillRule,
    inverted: bool,
) -> f32 {
    let mut acc = 0.0f64;
    for comp in components(flats) {
        let mut winding = 0i64;
        let mut drawn = false;
        for f in &flats[comp.clone()] {
            let n = f.pts.len();
            if n < 2 {
                continue;
            }
            drawn = true;
            winding += (0..n)
                .map(|i| winding_area(p, half, f.pts[i], f.pts[(i + 1) % n]))
                .sum::<i64>();
        }
        if drawn {
            acc = flats[comp.start].op.fold(acc, winding_cover(winding, rule));
        }
    }
    let cov = if inverted { 1.0 - acc } else { acc };
    cov.clamp(0.0, 1.0) as f32
}

/// A component's effective op and the segments of its closed loops.
pub(crate) type Loops = (PathOp, Vec<[[f64; 2]; 2]>);

/// What [`field_of`] reads of `flats` at heights `y`: each component that
/// draws, with the segments whose rows come within 1 of `y`. A segment further
/// off winds round no point of that height and is more than ½ away, so leaving
/// it out changes no value.
pub(crate) fn loops_near(flats: &[Flat], y: f64) -> Vec<Loops> {
    components(flats)
        .filter_map(|comp| {
            let op = flats[comp.start].op;
            let drawn = || flats[comp.clone()].iter().filter(|f| f.pts.len() >= 2);
            drawn().next()?;
            let segments = drawn()
                .flat_map(|f| {
                    let n = f.pts.len();
                    (0..n).map(move |i| [f.pts[i], f.pts[(i + 1) % n]])
                })
                .filter(|[a, b]| a[1].min(b[1]) <= y + 1.0 && a[1].max(b[1]) >= y - 1.0)
                .collect();
            Some((op, segments))
        })
        .collect()
}

/// `clamp(½ − signed distance)` from `p` to the fill of `loops`, components
/// folded as [`fill_coverage`] folds them: a field, not a coverage, for what
/// traces an outline or asks whether a point is inside.
pub(crate) fn field_of(p: [f64; 2], loops: &[Loops], rule: FillRule, inverted: bool) -> f32 {
    let mut acc = 0.0f64;
    for (op, segments) in loops {
        let mut dmin = f64::INFINITY;
        let (mut winding, mut odd) = (0i32, false);
        for &[a, b] in segments {
            dmin = dmin.min(seg_dist(p, a, b).0);
            // The component's subpaths wind together: windings sum, so an
            // inner subpath wound the other way cuts a hole.
            winding += winds(p, a, b);
            odd ^= crosses(p, a, b);
        }
        let inside = match rule {
            FillRule::NonZero => winding != 0,
            FillRule::EvenOdd => odd,
        };
        let signed = if inside { -dmin } else { dmin };
        acc = op.fold(acc, (0.5 - signed).clamp(0.0, 1.0));
    }
    let cov = if inverted { 1.0 - acc } else { acc };
    cov.clamp(0.0, 1.0) as f32
}

/// The width multiplier a stroke's profile states at arc-length fraction
/// `t` (1 with no profile).
fn profile_mult(s: &VectorStroke, t: f64) -> f64 {
    match &s.width_profile {
        Some(profile) => f64::from(profile.at(t as f32)),
        None => 1.0,
    }
}

/// The point at arc length `s` along a polyline (`loop_`, closed included).
pub(crate) fn point_at(pts: &[[f64; 2]], s: f64, closed: bool) -> [f64; 2] {
    if pts.is_empty() {
        return [0.0, 0.0];
    }
    let mut rem = s.max(0.0);
    let n = if closed { pts.len() } else { pts.len() - 1 };
    for i in 0..n {
        let a = pts[i % pts.len()];
        let b = pts[(i + 1) % pts.len()];
        let l = dist(a, b);
        if rem <= l || i + 1 == n {
            let t = if l <= 0.0 {
                0.0
            } else {
                (rem / l).clamp(0.0, 1.0)
            };
            return [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])];
        }
        rem -= l;
    }
    pts[0]
}

pub(crate) fn arc_len(pts: &[[f64; 2]], closed: bool) -> f64 {
    if pts.len() < 2 {
        return 0.0;
    }
    let n = if closed { pts.len() } else { pts.len() - 1 };
    (0..n)
        .map(|i| dist(pts[i % pts.len()], pts[(i + 1) % pts.len()]))
        .sum()
}

/// A stretch of a stroke's centre line: a whole subpath, or one dash of it.
/// What `vector_tiles::Stroke` files, for both devices.
pub(crate) struct StrokeRun<'a> {
    /// A subpath's own points, or a dash's.
    pub(crate) pts: Cow<'a, [[f64; 2]]>,
    /// A loop, whose band is aligned to its edge; an open run's is centred.
    pub(crate) closed: bool,
    /// The caps at the first and the last point: a dash's own ends are cut.
    pub(crate) caps: [LineCap; 2],
    /// The arc length along the subpath where the run begins, and the
    /// subpath's whole: where a `width_profile` is read.
    pub(crate) from: f64,
    pub(crate) total: f64,
}

impl StrokeRun<'_> {
    /// The stroke's width `arc` along the run.
    pub(crate) fn width_at(&self, s: &VectorStroke, arc: f64) -> f64 {
        let t = if self.total > 0.0 {
            (self.from + arc) / self.total
        } else {
            0.0
        };
        f64::from(s.width) * profile_mult(s, t)
    }
}

/// The most dashes and gaps one path's pattern may be laid into. Every dash is
/// a run held in memory and measured at each covered pixel; a dashed outline
/// drawn by hand or imported from a file has thousands.
pub(crate) const MAX_DASH_STEPS: u32 = 262_144;

/// Refuses, before any dash is laid, a pattern (pixels) that would cut a path
/// `arc` pixels long into more than [`MAX_DASH_STEPS`] pieces.
pub(crate) fn check_dash_steps(arc: f64, pattern: &[f64]) -> Result<(), PixlError> {
    let period: f64 = pattern.iter().sum();
    if arc / period * pattern.len() as f64 > f64::from(MAX_DASH_STEPS) {
        return Err(PixlError::invalid(
            "stroke.dashes",
            format!(
                "a period of {period} px along {arc} px of path makes more than {MAX_DASH_STEPS} dashes and gaps; state longer dashes or a wider stroke"
            ),
        ));
    }
    Ok(())
}

/// The on-intervals of arc length within `0..=total` for a pattern in pixels
/// (on, off, …; an odd pattern is repeated once, as SVG and PDF do), starting
/// `offset` into it. [`check_dash_steps`] bounds their number.
pub(crate) fn dash_intervals(total: f64, pattern: &[f64], offset: f64) -> Vec<(f64, f64)> {
    let pattern = if pattern.len() % 2 == 1 {
        [pattern, pattern].concat()
    } else {
        pattern.to_vec()
    };
    let period: f64 = pattern.iter().sum();
    let mut intervals = Vec::new();
    if total <= 0.0 || period <= 0.0 {
        return intervals;
    }
    let phase = offset.rem_euclid(period);
    // Locate the pattern entry holding `phase`.
    let (mut idx, mut acc) = (0usize, 0.0f64);
    while idx < pattern.len() && phase >= acc + pattern[idx] {
        acc += pattern[idx];
        idx += 1;
    }
    // Consumed within `pattern[idx]`.
    let mut used = phase - acc;
    if idx >= pattern.len() {
        (idx, used) = (0, 0.0);
    }
    let mut s = 0.0f64;
    while s < total {
        let end = (s + (pattern[idx] - used)).min(total);
        if idx.is_multiple_of(2) && end > s {
            intervals.push((s, end));
        }
        s = end;
        idx = (idx + 1) % pattern.len();
        used = 0.0;
    }
    intervals
}

/// The arc length at each vertex of a polyline; a loop's table ends with its
/// whole length, back at the first point.
pub(crate) fn arc_table(pts: &[[f64; 2]], closed: bool) -> Vec<f64> {
    let segments = match pts.len() {
        0 | 1 => 0,
        n if closed => n,
        n => n - 1,
    };
    std::iter::once(0.0)
        .chain((0..segments).scan(0.0, |arc, i| {
            *arc += dist(pts[i], pts[(i + 1) % pts.len()]);
            Some(*arc)
        }))
        .collect()
}

/// The polyline from arc length `s0` to `s1` along `pts`, whose
/// [`arc_table`] is `arcs`: both ends and the vertices strictly between.
pub(crate) fn arc_span(pts: &[[f64; 2]], arcs: &[f64], s0: f64, s1: f64) -> Vec<[f64; 2]> {
    let at = |s: f64| {
        let k = arcs
            .partition_point(|&a| a < s)
            .clamp(1, arcs.len().max(2) - 1)
            - 1;
        let (a, b) = (pts[k % pts.len()], pts[(k + 1) % pts.len()]);
        let len = arcs.get(k + 1).map_or(0.0, |end| end - arcs[k]);
        let t = if len > 0.0 {
            ((s - arcs[k]) / len).clamp(0.0, 1.0)
        } else {
            0.0
        };
        [a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1])]
    };
    let inner = arcs.partition_point(|&a| a <= s0)..arcs.partition_point(|&a| a < s1);
    std::iter::once(at(s0))
        .chain(inner.map(|j| pts[j % pts.len()]))
        .chain(std::iter::once(at(s1)))
        .collect()
}

/// The runs `s` draws along the subpaths of `flats` that `seen` keeps.
/// Refused by `stroke.dashes` past [`MAX_DASH_STEPS`], counted over all of
/// them.
pub(crate) fn stroke_runs<'a>(
    flats: &'a [Flat],
    s: &VectorStroke,
    seen: impl Fn(&Flat) -> bool,
) -> Result<Vec<StrokeRun<'a>>, PixlError> {
    let in_widths = |v: f32| f64::from(v) * f64::from(s.width);
    let pattern: Vec<f64> = s.dashes.iter().map(|&d| in_widths(d)).collect();
    if !pattern.is_empty() {
        let arc = flats.iter().map(|f| arc_len(&f.pts, f.closed)).sum();
        check_dash_steps(arc, &pattern)?;
    }
    // A run a subpath with no dashes: one block for them all.
    let mut runs = Vec::with_capacity(flats.len());
    for f in flats.iter().filter(|f| !f.pts.is_empty() && seen(f)) {
        if !pattern.is_empty() {
            let offset = in_widths(s.dash_offset);
            runs.extend(dash_runs(&f.pts, f.closed, &pattern, offset, s.cap));
            continue;
        }
        let closed = f.closed && f.pts.len() >= 2;
        runs.push(StrokeRun {
            pts: Cow::Borrowed(&f.pts),
            closed,
            caps: [s.cap; 2],
            from: 0.0,
            total: arc_len(&f.pts, closed),
        });
    }
    Ok(runs)
}

/// The dashes along a flattened subpath, `cap` on the path's own ends.
/// Pattern lengths are already in pixels.
fn dash_runs(
    pts: &[[f64; 2]],
    closed: bool,
    pattern: &[f64],
    offset: f64,
    cap: LineCap,
) -> Vec<StrokeRun<'static>> {
    let arcs = arc_table(pts, closed);
    let total_arc = arcs.last().copied().unwrap_or(0.0);
    let end = |at_path_end: bool| if at_path_end { cap } else { LineCap::Butt };
    dash_intervals(total_arc, pattern, offset)
        .into_iter()
        .map(|(s0, s1)| StrokeRun {
            pts: Cow::Owned(arc_span(pts, &arcs, s0, s1)),
            closed: false,
            caps: [end(!closed && s0 <= 0.0), end(!closed && s1 >= total_arc)],
            from: s0,
            total: total_arc,
        })
        .collect()
}

/// A [`VectorPaint`] resolved for sampling: a pattern's picture is read
/// once (linearised exactly as an image layer's) before the per-pixel
/// loop, so a pixel touches only the sampler.
pub(crate) enum ResolvedPaint {
    Solid([f32; 3]),
    Linear {
        stops: Vec<GradientStopPaint>,
        start: [f64; 2],
        end: [f64; 2],
    },
    Radial {
        stops: Vec<GradientStopPaint>,
        centre: [f64; 2],
        radius: f64,
    },
    Pattern {
        tile: Arc<Content>,
        scale: [f64; 2],
    },
}

/// The nearest texel of a tile `side` texels long, repeated at `scale` pixels
/// a texel, at `p` along an axis.
pub(crate) fn texel(p: f64, side: u32, scale: f64) -> u32 {
    ((p.rem_euclid(f64::from(side) * scale) / scale).floor() as i64).rem_euclid(i64::from(side))
        as u32
}

impl ResolvedPaint {
    pub(crate) fn resolve(
        paint: &VectorPaint,
        field: &str,
        ctx: &RunCtx<'_>,
    ) -> Result<Self, PixlError> {
        Ok(match paint {
            VectorPaint::Solid(c) => ResolvedPaint::Solid(*c),
            VectorPaint::LinearGradient { stops, start, end } => ResolvedPaint::Linear {
                stops: stops.clone(),
                start: [f64::from(start[0]), f64::from(start[1])],
                end: [f64::from(end[0]), f64::from(end[1])],
            },
            VectorPaint::RadialGradient {
                stops,
                centre,
                radius,
            } => ResolvedPaint::Radial {
                stops: stops.clone(),
                centre: [f64::from(centre[0]), f64::from(centre[1])],
                radius: f64::from(*radius),
            },
            VectorPaint::Pattern { source, scale } => ResolvedPaint::Pattern {
                tile: tile_content(source, field, ctx)?,
                scale: [f64::from(scale[0]), f64::from(scale[1])],
            },
        })
    }

    /// Whether every sample of it is a finite colour of alpha 1. A pattern's
    /// is whatever its tile holds.
    pub(crate) fn sound(&self) -> bool {
        let finite = |c: &[f32; 3]| c.iter().all(|v| v.is_finite());
        match self {
            ResolvedPaint::Solid(colour) => finite(colour),
            ResolvedPaint::Linear { stops, .. } | ResolvedPaint::Radial { stops, .. } => {
                stops.iter().all(|s| finite(&s.colour))
            }
            ResolvedPaint::Pattern { .. } => false,
        }
    }

    /// Straight-alpha colour at layer-space point `p` (alpha 1 except a
    /// pattern texel's own alpha).
    pub(crate) fn at(&self, p: [f64; 2]) -> [f32; 4] {
        match self {
            ResolvedPaint::Solid(c) => [c[0], c[1], c[2], 1.0],
            ResolvedPaint::Linear { stops, start, end } => {
                let d = [end[0] - start[0], end[1] - start[1]];
                let dd = d[0] * d[0] + d[1] * d[1];
                let t = if dd <= 0.0 {
                    0.0
                } else {
                    (((p[0] - start[0]) * d[0] + (p[1] - start[1]) * d[1]) / dd).clamp(0.0, 1.0)
                };
                let c = gradient_at(stops, t);
                [c[0], c[1], c[2], 1.0]
            }
            ResolvedPaint::Radial {
                stops,
                centre,
                radius,
            } => {
                let t = if *radius > 0.0 {
                    (dist(p, *centre) / radius).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let c = gradient_at(stops, t);
                [c[0], c[1], c[2], 1.0]
            }
            ResolvedPaint::Pattern { tile, scale } => {
                let Content {
                    width,
                    height,
                    ref data,
                    ..
                } = **tile;
                if width == 0 || height == 0 {
                    return [0.0, 0.0, 0.0, 0.0];
                }
                let ix = texel(p[0], width, scale[0]);
                let iy = texel(p[1], height, scale[1]);
                let k = (iy as usize * width as usize + ix as usize) * 4;
                [data[k], data[k + 1], data[k + 2], data[k + 3]]
            }
        }
    }
}

/// The colour of a gradient at `t` in `0..=1`: piecewise-linear between
/// stops, clamped to the end stops outside their range.
pub(crate) fn gradient_at(stops: &[GradientStopPaint], t: f64) -> [f32; 3] {
    let first = &stops[0];
    let last = &stops[stops.len() - 1];
    if t <= f64::from(first.position) {
        return first.colour;
    }
    if t >= f64::from(last.position) {
        return last.colour;
    }
    for w in stops.windows(2) {
        let (a, b) = (f64::from(w[0].position), f64::from(w[1].position));
        if t >= a && t <= b {
            let u = if b > a { (t - a) / (b - a) } else { 0.0 };
            return [0, 1, 2].map(|i| {
                (f64::from(w[0].colour[i])
                    + u * (f64::from(w[1].colour[i]) - f64::from(w[0].colour[i])))
                    as f32
            });
        }
    }
    last.colour
}

// ── Text ─────────────────────────────────────────────────────────────────────

// ── Compositing ──────────────────────────────────────────────────────────────

// ── Styles, warp, liquify, SmartImage, seam carving ────────────────────────
//
// Everything below is the layer-style / warp / liquify / SmartImage /
// carve addition. It is appended at the end of the file, away from the
// text raster above.

pub(crate) fn validate_warp(warp: &WarpGrid, field: &str) -> Result<(), PixlError> {
    if warp.cols < 2 {
        return Err(PixlError::invalid(
            &format!("{field}.cols"),
            format!("a warp grid needs at least 2 columns, got {}", warp.cols),
        ));
    }
    if warp.rows < 2 {
        return Err(PixlError::invalid(
            &format!("{field}.rows"),
            format!("a warp grid needs at least 2 rows, got {}", warp.rows),
        ));
    }
    let want = u64::from(warp.cols) * u64::from(warp.rows);
    if warp.offsets.len() as u64 != want {
        return Err(PixlError::invalid(
            &format!("{field}.offsets"),
            format!(
                "a {}×{} warp grid holds {want} offsets in row-major order, got {}",
                warp.cols,
                warp.rows,
                warp.offsets.len()
            ),
        ));
    }
    for (i, o) in warp.offsets.iter().enumerate() {
        finite2(format_args!("{field}.offsets[{i}]"), *o)?;
    }
    Ok(())
}

pub(crate) fn validate_liquify(liquify: &[LiquifyStroke], field: &str) -> Result<(), PixlError> {
    let total: usize = liquify.iter().map(|s| s.dabs.len()).sum();
    if total > BrushStrokes::MAX_DABS {
        return Err(PixlError::invalid(
            field,
            format!(
                "at most {} liquify dabs in all, got {total}",
                BrushStrokes::MAX_DABS
            ),
        ));
    }
    for (i, st) in liquify.iter().enumerate() {
        let sf = format_args!("{field}[{i}]");
        if st.dabs.is_empty() {
            return Err(PixlError::invalid(
                &format!("{sf}.dabs"),
                "a liquify stroke needs at least one dab",
            ));
        }
        for (j, d) in st.dabs.iter().enumerate() {
            let df = format_args!("{sf}.dabs[{j}]");
            for (name, v) in [("x", d.x), ("y", d.y)] {
                if !v.is_finite() || !(-1.0..=2.0).contains(&v) {
                    return Err(PixlError::invalid(
                        &format!("{df}.{name}"),
                        format!(
                            "must be finite and within -1..=2 (fractions of the content box), got {v}"
                        ),
                    ));
                }
            }
            if !d.radius.is_finite() || d.radius <= 0.0 || d.radius > 2.0 {
                return Err(PixlError::invalid(
                    &format!("{df}.radius"),
                    format!(
                        "must be finite, greater than 0 and at most 2 (a fraction of the content's shorter side), got {}",
                        d.radius
                    ),
                ));
            }
            finite2(format_args!("{df}.push"), d.push)?;
            if d.push[0].abs() > 1_000_000.0 || d.push[1].abs() > 1_000_000.0 {
                return Err(PixlError::invalid(
                    &format!("{df}.push"),
                    format!(
                        "must be within ±1000000 layer px per component, got {:?}",
                        d.push
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// The warp displacement at layer point `p`, bilinear over the grid
/// spanning `rect` (clamped to the box at its edges).
pub(crate) fn warp_displacement(warp: &WarpGrid, rect: [f64; 4], p: [f64; 2]) -> [f64; 2] {
    let (cols, rows) = (warp.cols as usize, warp.rows as usize);
    if cols < 2 || rows < 2 || warp.offsets.len() != cols * rows {
        return [0.0, 0.0];
    }
    let fx = if rect[2] > rect[0] {
        ((p[0] - rect[0]) / (rect[2] - rect[0]) * (cols - 1) as f64).clamp(0.0, (cols - 1) as f64)
    } else {
        0.0
    };
    let fy = if rect[3] > rect[1] {
        ((p[1] - rect[1]) / (rect[3] - rect[1]) * (rows - 1) as f64).clamp(0.0, (rows - 1) as f64)
    } else {
        0.0
    };
    let (x0, y0) = (fx.floor() as usize, fy.floor() as usize);
    let (x1, y1) = ((x0 + 1).min(cols - 1), (y0 + 1).min(rows - 1));
    let (tx, ty) = (fx - x0 as f64, fy - y0 as f64);
    let at = |x: usize, y: usize| warp.offsets[y * cols + x];
    let mix = |idx: usize| -> f64 {
        let v00 = f64::from(at(x0, y0)[idx]);
        let v10 = f64::from(at(x1, y0)[idx]);
        let v01 = f64::from(at(x0, y1)[idx]);
        let v11 = f64::from(at(x1, y1)[idx]);
        (v00 * (1.0 - tx) + v10 * tx) * (1.0 - ty) + (v01 * (1.0 - tx) + v11 * tx) * ty
    };
    [mix(0), mix(1)]
}

impl LiquifyDab {
    /// The dab's centre and radius in layer pixels, on the box `rect`
    /// (`[x0, y0, x1, y1]`).
    pub(crate) fn circle(&self, [x0, y0, x1, y1]: [f64; 4]) -> ([f64; 2], f64) {
        let (bw, bh) = (x1 - x0, y1 - y0);
        let c = [x0 + f64::from(self.x) * bw, y0 + f64::from(self.y) * bh];
        (c, f64::from(self.radius) * bw.min(bh))
    }
}

/// The summed liquify displacement at `p` (see [`LiquifyDab`]), clamped in
/// magnitude to the content box's diagonal. `dabs` are in stroke order, and
/// hold at least those that reach `p`.
pub(crate) fn liquify_displacement(
    p: [f64; 2],
    content: &Content,
    dabs: &[&LiquifyDab],
) -> [f64; 2] {
    if content.is_empty() {
        return [0.0, 0.0];
    }
    let rect = content.rect();
    let [x0, y0, x1, y1] = rect;
    let (bw, bh) = (x1 - x0, y1 - y0);
    let mut acc = [0.0f64; 2];
    for d in dabs {
        let (c, r) = d.circle(rect);
        if r <= 0.0 {
            continue;
        }
        let dist = (p[0] - c[0]).hypot(p[1] - c[1]);
        if dist >= r {
            continue;
        }
        let rho = dist / r;
        let u = (1.0 - rho).clamp(0.0, 1.0);
        let influence = u * u * (3.0 - 2.0 * u);
        acc[0] += f64::from(d.push[0]) * influence;
        acc[1] += f64::from(d.push[1]) * influence;
    }
    let mag = acc[0].hypot(acc[1]);
    let diag = bw.hypot(bh);
    if mag > diag && mag > 0.0 {
        let s = diag / mag;
        acc[0] *= s;
        acc[1] *= s;
    }
    acc
}

/// Two-pass chamfer (Manhattan) distance to the nearest seed pixel.
/// `outside_is_seed` states whether the outside of the plane counts as
/// seed (background, for a distance-to-background transform).
pub(crate) fn chamfer_distance(
    seed: &[bool],
    w: usize,
    h: usize,
    outside_is_seed: bool,
) -> Vec<f32> {
    const INF: f32 = 1.0e9;
    let mut d: Vec<f32> = seed.iter().map(|&s| if s { 0.0 } else { INF }).collect();
    let neigh = |d: &[f32], x: i64, y: i64, w: usize, h: usize| -> f32 {
        if x < 0 || y < 0 || x >= w as i64 || y >= h as i64 {
            if outside_is_seed { 0.0 } else { INF }
        } else {
            d[y as usize * w + x as usize]
        }
    };
    for y in 0..h as i64 {
        for x in 0..w as i64 {
            let i = y as usize * w + x as usize;
            if seed[i] {
                continue;
            }
            let mut best = INF;
            if x > 0 || outside_is_seed {
                best = best.min(neigh(&d, x - 1, y, w, h));
            }
            if y > 0 || outside_is_seed {
                best = best.min(neigh(&d, x, y - 1, w, h));
            }
            if best < INF {
                d[i] = best + 1.0;
            }
        }
    }
    for y in (0..h as i64).rev() {
        for x in (0..w as i64).rev() {
            let i = y as usize * w + x as usize;
            if seed[i] {
                continue;
            }
            let mut best = d[i];
            if x + 1 < w as i64 || outside_is_seed {
                best = best.min(neigh(&d, x + 1, y, w, h) + 1.0);
            }
            if y + 1 < h as i64 || outside_is_seed {
                best = best.min(neigh(&d, x, y + 1, w, h) + 1.0);
            }
            d[i] = best;
        }
    }
    d
}

/// Remove lowest-energy seams from `image` down to `target_width` ×
/// `target_height` (shrink only; enlarging is refused by `target_width` /
/// `target_height`). Vertical seams are removed first, one at a time,
/// then horizontal seams.
///
/// Energy is the gradient magnitude of the luma plane, where a sample is
/// normalised to `0..=1` (8-bit ÷ 255, 16-bit ÷ 65535, float as it stands;
/// alpha ignored) and luma is `0.2126 R + 0.7152 G + 0.0722 B` on the
/// colour channels (the grey sample for 1- and 2-channel images), with
/// central differences and replicated edges. Each seam is the
/// dynamic-programming minimum cumulative-energy path; ties go to the
/// smaller predecessor index (and the smaller end index), so the result
/// is deterministic and bit-identical at any `threads` (`1..=1024`, which
/// parallelises the energy rows only — the DP is sequential per seam).
/// Untouched pixels keep their exact stored bytes at the image's own
/// depth and channel count; the image's metadata is carried over.
///
/// This is a standalone helper: there is no carve layer kind. A caller
/// carves the source file, then places the result with an `Image` layer.
pub fn carve_image(
    image: &Image,
    target_width: u32,
    target_height: u32,
    threads: u32,
) -> Result<Image, PixlError> {
    if !(1..=1024).contains(&threads) {
        return Err(PixlError::invalid(
            "threads",
            format!("must be 1–1024, got {threads}"),
        ));
    }
    if image.width == 0 {
        return Err(PixlError::invalid("image.width", "must be at least 1"));
    }
    if image.height == 0 {
        return Err(PixlError::invalid("image.height", "must be at least 1"));
    }
    if target_width == 0 || target_width > image.width {
        return Err(PixlError::invalid(
            "target_width",
            format!(
                "seam carving shrinks only: target_width must be within 1..={}, got {target_width} — enlarge with a resample, not a carve",
                image.width
            ),
        ));
    }
    if target_height == 0 || target_height > image.height {
        return Err(PixlError::invalid(
            "target_height",
            format!(
                "seam carving shrinks only: target_height must be within 1..={}, got {target_height} — enlarge with a resample, not a carve",
                image.height
            ),
        ));
    }
    if !(1..=4).contains(&image.channels) {
        return Err(PixlError::invalid(
            "image.channels",
            format!("must be 1–4, got {}", image.channels),
        ));
    }
    let expected = (image.width as usize)
        .checked_mul(image.height as usize)
        .and_then(|n| n.checked_mul(image.channels as usize))
        .and_then(|n| n.checked_mul(image.depth.bytes()))
        .unwrap_or(usize::MAX);
    if image.data.len() != expected {
        return Err(PixlError::invalid(
            "image.data",
            format!(
                "a {}×{}×{} {:?} image holds {expected} bytes, got {}",
                image.width,
                image.height,
                image.channels,
                image.depth,
                image.data.len()
            ),
        ));
    }
    if target_width == image.width && target_height == image.height {
        return Ok(image.clone());
    }
    let stride = image.channels as usize * image.depth.bytes();
    let mut pixels = image.data.clone();
    let (mut w, mut h) = (image.width as usize, image.height as usize);
    while w > target_width as usize {
        carve_vertical_seam(
            &mut pixels,
            &mut w,
            h,
            stride,
            image.depth,
            image.channels as usize,
            threads as usize,
        );
    }
    while h > target_height as usize {
        carve_horizontal_seam(
            &mut pixels,
            w,
            &mut h,
            stride,
            image.depth,
            image.channels as usize,
            threads as usize,
        );
    }
    Ok(Image {
        width: target_width,
        height: target_height,
        channels: image.channels,
        depth: image.depth,
        data: pixels,
        meta: image.meta.clone(),
    })
}

fn carve_sample(data: &[u8], off: usize, depth: Depth) -> f32 {
    match depth {
        Depth::Eight => f32::from(data[off]) / 255.0,
        Depth::Sixteen => f32::from(u16::from_ne_bytes([data[off], data[off + 1]])) / 65535.0,
        Depth::F32 => f32::from_ne_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]]),
    }
}

fn carve_luma_plane(
    pixels: &[u8],
    w: usize,
    h: usize,
    stride: usize,
    depth: Depth,
    channels: usize,
    threads: usize,
) -> Vec<f32> {
    let bpp = depth.bytes();
    let mut luma = vec![0.0f32; w * h];
    let data = pixels;
    crate::par::for_each_run_min(
        &mut luma,
        w,
        crate::par::min_rows(w),
        &crate::par::Threads::Scoped(threads as u32),
        |first, rows| {
            for (yi, row) in rows.chunks_exact_mut(w).enumerate() {
                let y = first + yi;
                for (x, out) in row.iter_mut().enumerate() {
                    let base = (y * w + x) * stride;
                    *out = if channels >= 3 {
                        0.2126 * carve_sample(data, base, depth)
                            + 0.7152 * carve_sample(data, base + bpp, depth)
                            + 0.0722 * carve_sample(data, base + 2 * bpp, depth)
                    } else {
                        carve_sample(data, base, depth)
                    };
                }
            }
        },
    );
    luma
}

fn carve_energy_plane(
    pixels: &[u8],
    w: usize,
    h: usize,
    stride: usize,
    depth: Depth,
    channels: usize,
    threads: usize,
) -> Vec<f32> {
    let luma = carve_luma_plane(pixels, w, h, stride, depth, channels, threads);
    let mut energy = vec![0.0f32; w * h];
    crate::par::for_each_run_min(
        &mut energy,
        w,
        crate::par::min_rows(w),
        &crate::par::Threads::Scoped(threads as u32),
        |first, rows| {
            for (yi, row) in rows.chunks_exact_mut(w).enumerate() {
                let y = first + yi;
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(h - 1);
                for (x, out) in row.iter_mut().enumerate() {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w - 1);
                    let gx = luma[y * w + xp] - luma[y * w + xm];
                    let gy = luma[yp * w + x] - luma[ym * w + x];
                    *out = gx.hypot(gy);
                }
            }
        },
    );
    energy
}

#[allow(clippy::too_many_arguments)]
fn carve_vertical_seam(
    pixels: &mut Vec<u8>,
    w: &mut usize,
    h: usize,
    stride: usize,
    depth: Depth,
    channels: usize,
    threads: usize,
) {
    let energy = carve_energy_plane(pixels, *w, h, stride, depth, channels, threads);
    let (cw, ch) = (*w, h);
    let mut cum = energy.clone();
    let mut pred = vec![0usize; cw * ch];
    for y in 1..ch {
        for x in 0..cw {
            // Ties keep the smaller predecessor index: scan ascending.
            let mut chosen = x.saturating_sub(1);
            let mut chosen_v = cum[(y - 1) * cw + chosen];
            for cand in [x.saturating_sub(1), x, (x + 1).min(cw - 1)] {
                let v = cum[(y - 1) * cw + cand];
                if v < chosen_v || (v == chosen_v && cand < chosen) {
                    chosen = cand;
                    chosen_v = v;
                }
            }
            cum[y * cw + x] = energy[y * cw + x] + chosen_v;
            pred[y * cw + x] = chosen;
        }
    }
    let mut end_x = 0usize;
    for x in 1..cw {
        if cum[(ch - 1) * cw + x] < cum[(ch - 1) * cw + end_x] {
            end_x = x;
        }
    }
    let mut seam = vec![0usize; ch];
    seam[ch - 1] = end_x;
    for y in (1..ch).rev() {
        seam[y - 1] = pred[y * cw + seam[y]];
    }
    let mut out = Vec::with_capacity((cw - 1) * ch * stride);
    for (y, &sx) in seam.iter().enumerate() {
        let row = y * cw * stride;
        out.extend_from_slice(&pixels[row..row + sx * stride]);
        out.extend_from_slice(&pixels[row + (sx + 1) * stride..row + cw * stride]);
    }
    *pixels = out;
    *w -= 1;
}

#[allow(clippy::too_many_arguments)]
fn carve_horizontal_seam(
    pixels: &mut Vec<u8>,
    w: usize,
    h: &mut usize,
    stride: usize,
    depth: Depth,
    channels: usize,
    threads: usize,
) {
    let energy = carve_energy_plane(pixels, w, *h, stride, depth, channels, threads);
    let (cw, ch) = (w, *h);
    let mut cum = energy.clone();
    let mut pred = vec![0usize; cw * ch];
    for x in 1..cw {
        for y in 0..ch {
            let mut chosen = y;
            let mut chosen_v = cum[y * cw + (x - 1)];
            for cand in [y.saturating_sub(1), y, (y + 1).min(ch - 1)] {
                let v = cum[cand * cw + (x - 1)];
                if v < chosen_v || (v == chosen_v && cand < chosen) {
                    chosen = cand;
                    chosen_v = v;
                }
            }
            cum[y * cw + x] = energy[y * cw + x] + chosen_v;
            pred[y * cw + x] = chosen;
        }
    }
    let mut end_y = 0usize;
    for y in 1..ch {
        if cum[y * cw + (cw - 1)] < cum[end_y * cw + (cw - 1)] {
            end_y = y;
        }
    }
    let mut seam = vec![0usize; cw];
    seam[cw - 1] = end_y;
    for x in (1..cw).rev() {
        seam[x - 1] = pred[seam[x] * cw + x];
    }
    let mut out = vec![0u8; cw * (ch - 1) * stride];
    for (x, &sy) in seam.iter().enumerate() {
        for y in 0..ch {
            if y == sy {
                continue;
            }
            let dy = if y < sy { y } else { y - 1 };
            let s = (y * cw + x) * stride;
            let d = (dy * cw + x) * stride;
            out[d..d + stride].copy_from_slice(&pixels[s..s + stride]);
        }
    }
    *pixels = out;
    *h -= 1;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A cubic is cut into a chord for every two pixels of its control polygon,
    /// rounded up: sides of 5, so on a whole number and beside one.
    #[test]
    fn a_curves_chords_are_half_its_polygon() {
        let (a, b, c) = ([0.0, 0.0], [3.0, 4.0], [6.0, 8.0]);
        assert_eq!(chords([a, b, c, [6.0, 8.0]]), 5);
        assert_eq!(chords([a, b, c, [9.0, 12.0]]), 8);
    }

    /// The tabled weights and the box folded with the points give, to the bit,
    /// the Bernstein formula at `k / steps` and the box of the points kept.
    #[test]
    fn a_flattened_curve_is_the_formulas_points() {
        // Handles far enough apart to reach every count up to 64, an end on
        // its start, one a hair off it (dropped), and a point that is no
        // number.
        let knot = |a: [f32; 2], i: [f32; 2], o: [f32; 2]| Knot {
            anchor: a,
            in_ctrl: i,
            out_ctrl: o,
        };
        let mut paths: Vec<Vec<Knot>> = (1..=70u16)
            .map(|k| {
                let s = f32::from(k) * 1.37;
                vec![
                    knot([0.1, 0.2], [0.1, 0.2], [s, -0.3]),
                    knot([s, s * 0.7], [s * 0.9, 0.4], [s, s]),
                    knot([-s, 0.5], [0.3, s], [-s, 0.5]),
                ]
            })
            .collect();
        let at = |x: f32, y: f32| knot([x, y], [x, y], [x, y]);
        paths.push(vec![at(1.0, 1.0), at(5.0, 1.0), at(1.0, 1.0)]);
        paths.push(vec![at(3.0, 4.0)]);
        paths.push(vec![at(0.0, 0.0), at(f32::NAN, 2.0), at(7.0, 9.0)]);
        for (knots, closed) in paths.iter().flat_map(|k| [(k, false), (k, true)]) {
            let sp = Subpath {
                closed,
                knots: knots.clone(),
                op: PathOp::Combine,
            };
            let mut want: Vec<[f64; 2]> = Vec::new();
            for [p0, c1, c2, p1] in cubics(&sp) {
                let steps = chords([p0, c1, c2, p1]);
                if want.is_empty() {
                    want.push(p0);
                }
                for k in 1..=steps {
                    let t = k as f64 / steps as f64;
                    let u = 1.0 - t;
                    want.push([0, 1].map(|a| {
                        u * u * u * p0[a]
                            + 3.0 * u * u * t * c1[a]
                            + 3.0 * u * t * t * c2[a]
                            + t * t * t * p1[a]
                    }));
                }
            }
            let near =
                |a: [f64; 2], b: [f64; 2]| [0, 1].iter().all(|&i| (a[i] - b[i]).abs() < 1e-12);
            if closed && want.len() > 1 && near(want[0], want[want.len() - 1]) {
                want.pop();
            }
            let bounds = want.iter().fold(NOWHERE, |b, &p| boxed(b, p));
            let flat = &flatten(&VectorPath {
                subpaths: vec![sp],
                fill_rule: FillRule::NonZero,
                inverted: false,
            })[0];
            // Any NaN for another: the bits of one are the processor's own.
            let bits = |v: &[[f64; 2]]| -> Vec<u64> {
                let one = |x: f64| if x.is_nan() { u64::MAX } else { x.to_bits() };
                v.as_flattened().iter().map(|&x| one(x)).collect()
            };
            assert_eq!(bits(&flat.pts), bits(&want), "{knots:?} {closed}");
            assert_eq!(bits(&flat.bounds), bits(&bounds), "{knots:?} {closed}");
        }
    }

    /// A name takes every coordinate of a knot by its bits; text keeps the
    /// fields.
    #[test]
    fn a_knots_name_tells_every_coordinate() {
        let named = |knot: &Knot| {
            let kept = crate::graph::Kept::from(*knot);
            kept.name().expect("named")
        };
        let knot = Knot {
            anchor: [1.0, 2.0],
            in_ctrl: [3.0, 4.0],
            out_ctrl: [5.0, 0.0],
        };
        for i in 0..6 {
            let mut points = [knot.anchor, knot.in_ctrl, knot.out_ctrl];
            let value = &mut points[i / 2][i % 2];
            // The last is `-0.0`, which is not `0.0`.
            *value = -*value;
            let [anchor, in_ctrl, out_ctrl] = points;
            let other = Knot {
                anchor,
                in_ctrl,
                out_ctrl,
            };
            assert_ne!(named(&other), named(&knot), "coordinate {i}");
        }
        assert_eq!(
            serde_json::to_string(&knot).expect("text"),
            r#"{"anchor":[1.0,2.0],"in_ctrl":[3.0,4.0],"out_ctrl":[5.0,0.0]}"#
        );
    }

    /// The field of a square with a square hole, against the boxes' own
    /// signed distances, from lists built for each height.
    #[test]
    fn a_rows_segments_give_the_field_of_them_all() {
        let square = |lo: f64, hi: f64, turned: bool, op: PathOp| {
            let mut pts = vec![[lo, lo], [hi, lo], [hi, hi], [lo, hi]];
            if turned {
                pts.reverse();
            }
            Flat {
                pts,
                closed: true,
                op,
                bounds: [[lo; 2], [hi; 2]],
            }
        };
        let flats = [
            square(0.0, 20.0, false, PathOp::Combine),
            square(6.0, 14.0, true, PathOp::Join),
        ];
        // Signed distance to a square: negative inside.
        let signed = |p: [f64; 2], lo: f64, hi: f64| {
            let q = p.map(|v| (v - (lo + hi) / 2.0).abs() - (hi - lo) / 2.0);
            q[0].max(0.0).hypot(q[1].max(0.0)) + q[0].max(q[1]).min(0.0)
        };
        for rule in [FillRule::NonZero, FillRule::EvenOdd] {
            for j in -12..=96 {
                let y = f64::from(j) / 4.0 + 0.0625;
                let loops = loops_near(&flats, y);
                for i in -12..=96 {
                    let p = [f64::from(i) / 4.0 + 0.0625, y];
                    let d = signed(p, 0.0, 20.0).max(-signed(p, 6.0, 14.0));
                    let want = (0.5 - d).clamp(0.0, 1.0) as f32;
                    let got = field_of(p, &loops, rule, false);
                    assert!((got - want).abs() < 1e-6, "{rule:?} {p:?}: {got} {want}");
                }
            }
        }
    }
}
