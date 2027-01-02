//! Compositions: a layer **graph** evaluated at a stated time.
//!
//! Source logic, cited: storytold/effectcraft's `crates/project`
//! (`comp.rs`/`layer.rs`/`layers.rs`: a comp is a named layer stack with
//! parent links, track mattes and nested-comp sources), `crates/model`
//! (the flat project/comp/layer graph those stacks hang from),
//! `crates/render` (`eval.rs`: a layer's property at comp time maps to a
//! local time, and layer-to-comp space is the parent chain composed), and
//! `crates/time` (exact tick time — here [`crate::video::Time`]). The
//! evaluation is a pure function of (graph, `at`): the same [`Comp`] and
//! library at the same [`Time`] make the same pixels at any thread count.
//!
//! PIXL adaptations, stated rather than inherited:
//!
//! - **Names are the graph keys.** EffectCraft layers/comp are id-keyed;
//!   here a parent, a matte source and a [`CompKind::CompRef`] target name
//!   their layer/comp by [`CompLayer::name`] / [`Comp::name`], unique
//!   within their comp, refused by field when duplicated or missing. A
//!   cycle of comps, parents, mattes or expressions is refused by `graph`
//!   as `a -> b -> a` (`validate_graph`, which the lowering and the Lottie
//!   export both run first).
//! - **A [`CompLayer`] wraps graph fields beside a
//!   [`DocumentLayer`]**, instead of re-stating transform/opacity beside
//!   the graph fields: [`CompKind::Document`] carries the layer PIXL
//!   composites, and `parent`/`matte`/`depth`/`transform4`/`animation`/
//!   `expressions`/`motion_blur` sit beside it. Animated values in
//!   [`AnimLayer`] **override** the wrapped layer's fields when present as
//!   `Param::Animated`; a `Param::Constant` animation field leaves the
//!   wrapped value as it stands — the override is the *animation*, stated
//!   in the field. [`CompKind::Null`]/[`CompKind::CompRef`] have no
//!   wrapped layer: their base pose is identity (opacity 1, no
//!   offset/scale/rotation, anchor 0), which an animation or expression
//!   then overrides.
//! - **One graph lowering, no document bake.** Each layer lowers to graph
//!   nodes (`crate::graph::lower::comp::graph_from_comp`): animated values
//!   become `Curve::Keys`, expressions `Curve::Expr` over the named value
//!   nodes, the parent chain nested `Transform3` nodes (or a stored
//!   `transform4` as a `Matrix4`), the layer's content a document content
//!   node (or a `Subgraph` for a nested comp), a `Place` through the layer
//!   transform and an optional per-layer `ShutterIntegrate`. Every edge
//!   carries linear PixlRGB `f32`; no intermediate file, PNG encode/decode
//!   bridge or quantisation sits between layers. Null layers contribute
//!   their transform to descendants and paint nothing; a disabled
//!   Document-kind layer still transforms its children while painting
//!   nothing.
//! - **World transforms** compose down the parent chain as nested
//!   `Transform3` nodes, `anchor` pivoting scale and rotation; a sheared
//!   parent chain stays a genuine affine in the graph rather than being
//!   decomposed back into a `LayerTransform`. `depth` is stored and used
//!   **only** for the comp camera and depth sorting; it never reorders
//!   painting on its own.
//! - **`transform4`** (column-major) replaces the layer's local transform
//!   with a `Matrix4`. Perspective terms `m[3]`, `m[7]`, `m[11]` past
//!   `1e-6` are refused by `matrix` (validation names them by
//!   `layers[i].transform4`): the stored matrix is affine; a camera's
//!   `Place` makes perspective. `m[15]` is ignored.
//! - **Expressions** evaluate through the shared
//!   `crate::expr::eval(expr, &ExprCtx)` contract, in topological order,
//!   after the animated base values: vars are `time`, `index` (the
//!   layer's 0-based painting position), `opacity` (its current value),
//!   `audio` (the RMS level of the request's [`AudioBuffer`] mono mix in
//!   a ±50 ms window at `at`; `0` when no audio is stated) and
//!   `layer:<name>.opacity` for every layer already evaluated (a
//!   self-reference reads its own current value and adds no edge). An
//!   opacity result is clamped to `0..=1` (a slider's range); offsets,
//!   scales and rotation must be finite, a scale must not be `0`.
//! - **Track mattes** take the matte source's placed linear PixlRGB
//!   picture as a coverage `Plane`: its alpha, or its luma of straight
//!   RGB × alpha using PixlRGB's own luminance weights
//!   (`crate::color::pixlrgb::luma`, the Y row of its RGB→XYZ matrix —
//!   not Rec.709's coefficients), inverted when the mode says so. The
//!   plane is the layer's mask, intersected with any mask the layer
//!   states; the matte source paints nothing and is excluded from the
//!   comp. A Null matte source is an all-zero plane. The matte is `f32`
//!   in memory: no 8-bit grey PNG or raster-mask round-trip.
//! - **Nested comps** ([`CompKind::CompRef`]) lower as a `Subgraph` of the
//!   named comp from the library at the same render time: the inner comp
//!   produces a linear PixlRGB `f32` image in the same graph, with no PNG
//!   bridge, no quantisation and no clamp to `0..=1`. The layer composites
//!   it with `Normal` blend (a CompRef layer states no blend of its own)
//!   and its evaluated opacity, transform and mask.
//! - **Motion blur** ([`Shutter`], per layer) lowers to a per-layer
//!   `ShutterIntegrate` node averaging linear PixlRGB frames premultiplied
//!   over `samples` sub-times centred on `at` across `span_secs`.
//! - **Camera** ([`Camera`]): lowers to a graph `Camera` node at the
//!   canvas-frame eye `(w/2 + position.x, h/2 + position.y,
//!   position.z − focal_px)` with a perspective projection matching
//!   `focal_px`; layer `depth` places the layer along z. Without a camera
//!   the comp is orthographic and a flat layer does not move. It may turn,
//!   have a lens, move over time ([`CameraAnimation`]) and be switched for
//!   another at stated times ([`CameraCut`]).
//! - **Space** ([`LayerSpace`]): depth, tilt and 4×4 over time, and the
//!   surface the scene's lights and shadows meet. Lights, meshes and
//!   extrusions are layers too ([`CompKind`]); they and the surface need
//!   `DepthSorted`, which draws the comp as one scene.

use std::collections::{HashMap, HashSet};

use crate::document::{DocumentLayer, TextFont, VectorPath, finite};
use crate::error::PixlError;
use crate::graph::nodes::scene::scene_extrude::SceneExtrude;
use crate::graph::nodes::scene::scene_mesh::SceneMesh;
use crate::graph::nodes::scene::scene_shadow::ShadowRole;
use crate::graph::value::{DepthOfField, SceneLight, Shading};
use crate::video::{Lerp, Param, Time, Track};

/// A composition: a canvas and its layers, bottom first (painting order,
/// as a [`Document`]'s).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Comp {
    /// What a `CompRef` and the library know it by.
    pub name: String,
    /// The canvas width in pixels, at least 1.
    pub width: u32,
    /// The canvas height in pixels, at least 1.
    pub height: u32,
    /// At least one. Painting order: the first layer is at the bottom.
    pub layers: Vec<CompLayer>,
    /// How the graph lowering (`graph::lower::comp`) orders the layers'
    /// pictures.
    pub ordering: LayerOrdering,
}

/// How a comp's layers cover each other.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum LayerOrdering {
    /// In list order, each composited over the ones below with its blend,
    /// opacity, mask and matte; depth never reorders.
    Painter,
    /// By depth: every layer an unlit image plane in one scene, drawn by
    /// `SceneRender` through the comp's camera (or the camera that frames
    /// the canvas), each sample's surfaces sorted back to front, so layers
    /// that pass through each other intersect. A layer keeps its matte, mask,
    /// blend and shutter; the blend meets whatever is behind the layer at
    /// each sample. A `Dissolve` blend is refused.
    DepthSorted,
}

/// One layer of the graph. See the module docs for how the fields beside
/// the wrapped [`DocumentLayer`] (in [`CompKind::Document`]) interact:
/// this struct's `enabled` ANDs with the wrapped layer's, and the lowered
/// layer is keyed by this layer's `name`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CompLayer {
    /// The graph key: unique within the comp, non-empty — parents, mattes
    /// and expression references name it.
    pub name: String,
    /// What the layer is.
    pub kind: CompKind,
    /// The parent layer's name (same comp), composed over this layer's
    /// local transform. A disabled or Null parent still transforms its
    /// children.
    pub parent: Option<String>,
    /// A track matte over this layer (see the module docs).
    pub matte: Option<MatteRef>,
    /// Stored depth, used only by [`Camera`] parallax. `None` is flat (0).
    pub depth: Option<f32>,
    /// A stored 4×4 (column-major) replacing the local affine with its 2D
    /// part; perspective terms are refused (module docs).
    pub transform4: Option<[f32; 16]>,
    /// Animated overrides of the wrapped layer's pose/opacity. Every
    /// field is stated by the caller; there is no default `AnimLayer`.
    pub animation: AnimLayer,
    /// Expression bindings, applied in order after the animated values.
    pub expressions: Vec<ParamBinding>,
    /// Motion-blur shutter for this layer (module docs).
    pub motion_blur: Option<Shutter>,
    /// `false` paints nothing (the wrapped layer's `enabled` still
    /// applies); the layer still transforms its children.
    pub enabled: bool,
    /// What the layer states of itself in three dimensions; `None` for a
    /// layer that states nothing.
    pub space: Option<LayerSpace>,
}

/// A layer in three dimensions. Every field is optional on its own: `None`
/// leaves the layer as it is without it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LayerSpace {
    /// The depth over time, in canvas pixels into the screen, in place of
    /// [`CompLayer::depth`]; read where that is (with a camera, or by
    /// `DepthSorted`).
    pub depth: Option<Param<f32>>,
    /// `[x, y]` degrees about the canvas X and Y axes through the anchor
    /// (with the rotation, `Rz · Ry · Rx`).
    pub tilt_degrees: Option<Param<[f32; 2]>>,
    /// The 4×4 over time (column-major, element by element between keys), in
    /// place of [`CompLayer::transform4`] and refused as it is past affine.
    pub transform4: Option<Track<[f32; 16]>>,
    /// Whether the scene's lights act on a flat layer, and its material;
    /// `None` is `Unlit`. Needs `DepthSorted`. A mesh and an extrusion state
    /// theirs in their kind.
    pub shading: Option<Shading>,
    /// What the layer throws on the shadow maps and whether shadows fall on
    /// it (`CompOptions::shadows` states the maps). Needs `DepthSorted`.
    pub shadow: Option<ShadowRole>,
}

impl Lerp for [f32; 16] {
    fn lerp(a: [f32; 16], b: [f32; 16], u: f32) -> [f32; 16] {
        std::array::from_fn(|k| f32::lerp(a[k], b[k], u))
    }
}

/// What a [`CompLayer`] is: a document layer to paint, a parenting-only
/// null, or a nested composition by name from the [`CompLibrary`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[allow(clippy::large_enum_variant)]
pub enum CompKind {
    /// A document layer to paint.
    Document(DocumentLayer),
    /// No pixels: contributes its transform to descendants through the
    /// parent chain and paints nothing.
    Null,
    /// The named comp in the library, lowered as a `Subgraph` (linear
    /// PixlRGB `f32`) and composited as an image layer.
    CompRef(String),
    /// A light of the scene at the layer's pose, shining into the screen
    /// (a point or spot light at the pose's origin). Needs `DepthSorted`.
    Light(SceneLight),
    /// A mesh (`Resources::meshes[key]`, or a built-in shape) at the layer's
    /// pose, standing upright: its +Y is up the canvas, its units canvas
    /// pixels. Needs `DepthSorted`.
    Mesh(SceneMesh),
    /// A path or text made solid: its front at the layer's pose, `depth`
    /// into the screen. Needs `DepthSorted`.
    Extrude {
        /// What is filled and made deep, in layer pixels.
        outline: Outline,
        /// The solid: depth, bevel, sides, material and flatness.
        solid: SceneExtrude,
    },
}

impl CompKind {
    /// Whether the layer is a thing of the scene itself and no flat picture.
    pub(crate) fn in_space(&self) -> bool {
        match self {
            CompKind::Light(_) | CompKind::Mesh(_) | CompKind::Extrude { .. } => true,
            CompKind::Document(_) | CompKind::Null | CompKind::CompRef(_) => false,
        }
    }
}

/// What a [`CompKind::Extrude`] fills.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub enum Outline {
    /// A vector path, filled by its rule.
    Path(VectorPath),
    /// Text, laid out as a document's unframed text layer: lines at `'\n'`,
    /// 1.25 × `size_px` tall.
    Text {
        /// The text.
        text: String,
        /// The top-left of the first line.
        at: [f32; 2],
        /// The font size in pixels.
        size_px: f32,
        /// The font.
        font: TextFont,
    },
}

/// Animated overrides of a layer's opacity and transform. `Some` states
/// the override; `Param::Animated` is sampled at `at`, `Param::Constant`
/// leaves the wrapped layer's value (module docs).
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct AnimLayer {
    /// An animated opacity, clamped to `0..=1`; `None` leaves the layer's.
    pub opacity: Option<Param<f32>>,
    /// An animated `[x, y]` movement in canvas pixels; `None` leaves the layer's.
    pub offset: Option<Param<[f32; 2]>>,
    /// Animated `[x, y]` scale factors, never 0 (negative mirrors); `None` leaves the layer's.
    pub scale: Option<Param<[f32; 2]>>,
    /// An animated rotation in degrees about the anchor, clockwise on screen;
    /// `None` leaves the layer's.
    pub rotation_degrees: Option<Param<f32>>,
}

/// A track matte: the named layer (same comp) whose rendered alpha or
/// luma (`color::pixlrgb::luma` of straight RGB × alpha) becomes this
/// layer's mask, and how.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct MatteRef {
    /// The name of the layer read.
    pub source: String,
    /// Which of its planes becomes the mask.
    pub mode: MatteMode,
}

/// Which plane of the matte source a [`MatteRef`] reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum MatteMode {
    /// The matte source's alpha (1 where it has none).
    Alpha,
    /// One minus that alpha.
    AlphaInverted,
    /// PixlRGB's luma (`color::pixlrgb::luma`, the Y row of its RGB→XYZ
    /// matrix) of straight RGB times alpha.
    Luma,
    /// One minus that luma.
    LumaInverted,
}

/// One expression bound to one animated property of a layer.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct ParamBinding {
    /// The property driven.
    pub target: ParamTarget,
    /// The expression's text (`crate::expr`).
    pub expr: String,
}

/// The property an expression drives.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
pub enum ParamTarget {
    /// The layer's opacity, clamped to `0..=1`.
    Opacity,
    /// The `x` of the offset, in canvas pixels.
    OffsetX,
    /// The `y` of the offset, in canvas pixels.
    OffsetY,
    /// The horizontal scale factor, not 0.
    ScaleX,
    /// The vertical scale factor, not 0.
    ScaleY,
    /// The rotation in degrees.
    Rotation,
}

/// A motion-blur shutter: `samples` frames spread over `span_secs`,
/// centred on `at` (module docs).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Shutter {
    /// How long the shutter is open, in seconds, finite and at least 0.
    pub span_secs: f64,
    /// How many moments are averaged, `1..=64`.
    pub samples: u32,
}

/// The registry of named comps a [`CompKind::CompRef`] resolves against.
#[derive(Debug, Clone, Default, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CompLibrary {
    /// Each comp by its name.
    pub comps: HashMap<String, Comp>,
}

impl CompLibrary {
    /// An empty registry, for the caller to `add` into (or to construct
    /// as a literal).
    pub fn empty() -> CompLibrary {
        CompLibrary {
            comps: HashMap::new(),
        }
    }

    /// Register `comp` under its name. A second comp of the same name is
    /// refused by `library.comps` — replace by removing first, so a
    /// changed registry is a stated act, not a silent overwrite.
    pub fn add(&mut self, comp: Comp) -> Result<(), PixlError> {
        if self.comps.contains_key(&comp.name) {
            return Err(PixlError::invalid(
                "library.comps",
                format!(
                    "a comp named {:?} is already registered — remove it first to replace it",
                    comp.name
                ),
            ));
        }
        self.comps.insert(comp.name.clone(), comp);
        Ok(())
    }

    /// The comp registered as `name`, if any.
    pub fn get(&self, name: &str) -> Option<&Comp> {
        self.comps.get(name)
    }
}

/// A 2.5D camera: `focal_px > 0` in pixels, `position` in the canvas frame
/// (`x`, `y` on the canvas, `z` depth from the canvas plane). See the
/// module docs for the graph `Camera` node it lowers to.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct Camera {
    /// The focal length in pixels, above 0: the eye stands this far in front of
    /// the canvas, which it sees at its own size.
    pub focal_px: f32,
    /// `[x, y, z]` movement of the eye from in front of the canvas's centre, in
    /// pixels (x right, y down, z into the screen).
    pub position: [f32; 3],
    /// `[x, y, z]` degrees the camera turns about the canvas axes through its
    /// eye (`Rz · Ry · Rx`); `None` looks straight into the screen.
    pub rotation_degrees: Option<[f32; 3]>,
    /// The scene camera's lens, its diameter and focus distance in canvas
    /// pixels; `None` is a pinhole. A thin lens needs `DepthSorted`.
    pub depth_of_field: Option<DepthOfField>,
    /// What moves over time; `None` for a camera that stands.
    pub animation: Option<CameraAnimation>,
}

/// A camera's numbers over time. Each track stated takes the place of the
/// camera's constant.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CameraAnimation {
    /// The focal length, every key above 0.
    pub focal_px: Option<Track<f32>>,
    /// The eye's movement.
    pub position: Option<Track<[f32; 3]>>,
    /// The turn.
    pub rotation_degrees: Option<Track<[f32; 3]>>,
    /// The lens's diameter, every key above 0; needs a thin lens.
    pub aperture_diameter: Option<Track<f32>>,
    /// The depth that stays sharp, every key above 0; needs a thin lens.
    pub focus_distance: Option<Track<f32>>,
}

/// A change of camera: from `at` on, the comp is seen through `camera`.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct CameraCut {
    /// The comp time of the change; strictly later than the cut before.
    pub at: Time,
    /// The camera from then on.
    pub camera: Camera,
}

impl Camera {
    /// Refuse the numbers that the `Camera` node cannot check before they are
    /// written into a curve, by field under `field`.
    pub(crate) fn check(&self, field: &str) -> Result<(), PixlError> {
        let positive = |f: String, v: f64| match v.is_finite() && v > 0.0 {
            true => Ok(()),
            false => Err(invalid(&f, "must be finite and above 0".into())),
        };
        positive(format!("{field}.focal_px"), f64::from(self.focal_px))?;
        for (name, v) in [
            ("position", Some(self.position)),
            ("rotation_degrees", self.rotation_degrees),
        ] {
            for (k, x) in v.into_iter().flatten().enumerate() {
                finite(format_args!("{field}.{name}[{k}]"), x)?;
            }
        }
        let thin = match self.depth_of_field {
            Some(DepthOfField::ThinLens {
                aperture_diameter,
                focus_distance,
                ..
            }) => {
                let f = format!("{field}.depth_of_field");
                positive(format!("{f}.aperture_diameter"), aperture_diameter)?;
                positive(format!("{f}.focus_distance"), focus_distance)?;
                true
            }
            Some(DepthOfField::Off) | None => false,
        };
        let Some(a) = &self.animation else {
            return Ok(());
        };
        let f = format!("{field}.animation");
        for (name, track, of_lens) in [
            ("focal_px", &a.focal_px, false),
            ("aperture_diameter", &a.aperture_diameter, true),
            ("focus_distance", &a.focus_distance, true),
        ] {
            let Some(track) = track else { continue };
            if of_lens && !thin {
                return Err(invalid(
                    &format!("{f}.{name}"),
                    "moves a lens the camera does not have; state depth_of_field".into(),
                ));
            }
            track_times(track, &format!("{f}.{name}"))?;
            for (i, k) in track.keys.iter().enumerate() {
                positive(format!("{f}.{name}.keys[{i}].value"), f64::from(k.value))?;
            }
        }
        for (name, track) in [
            ("position", &a.position),
            ("rotation_degrees", &a.rotation_degrees),
        ] {
            let Some(track) = track else { continue };
            track_times(track, &format!("{f}.{name}"))?;
            for (i, k) in track.keys.iter().enumerate() {
                for x in k.value {
                    finite(format_args!("{f}.{name}.keys[{i}].value"), x)?;
                }
            }
        }
        Ok(())
    }
}

// ── Validation ─────────────────────────────────────────────────────────────

fn invalid(field: &str, detail: String) -> PixlError {
    PixlError::invalid(field, detail)
}

/// Validate one comp's own fields and graph references (names exist in
/// `lookup`), and its layer-level topological order (cycles refused).
fn validate_comp<'a>(
    comp: &Comp,
    lookup: &dyn Fn(&str) -> Option<&'a Comp>,
) -> Result<Vec<usize>, PixlError> {
    if comp.width == 0 {
        return Err(invalid("comp.width", "must be at least 1".into()));
    }
    if comp.height == 0 {
        return Err(invalid("comp.height", "must be at least 1".into()));
    }
    if comp.layers.is_empty() {
        return Err(invalid(
            "comp.layers",
            "a comp needs at least one layer — state the layers to evaluate, bottom first".into(),
        ));
    }
    let mut seen: HashMap<&str, usize> = HashMap::new();
    for (i, l) in comp.layers.iter().enumerate() {
        if l.name.is_empty() {
            return Err(invalid(
                &format!("layers[{i}].name"),
                "a layer name is its graph key — state a non-empty name".into(),
            ));
        }
        if let Some(j) = seen.insert(l.name.as_str(), i) {
            return Err(invalid(
                &format!("layers[{i}].name"),
                format!(
                    "duplicate layer name {:?} (first at layers[{j}]): names are graph keys, so a comp states each once",
                    l.name
                ),
            ));
        }
    }
    let has = |n: &str| seen.contains_key(n);
    for (i, l) in comp.layers.iter().enumerate() {
        let f = format!("layers[{i}]");
        if let Some(p) = &l.parent {
            if p == &l.name {
                return Err(invalid(
                    &format!("{f}.parent"),
                    format!(
                        "layer {:?} cannot be its own parent — the cycle 'graph' would spell out is shorter stated here",
                        l.name
                    ),
                ));
            }
            if !has(p) {
                return Err(invalid(
                    &format!("{f}.parent"),
                    format!(
                        "parent layer {p:?} is not in comp {:?} — state a layer name in this comp",
                        comp.name
                    ),
                ));
            }
        }
        if let Some(m) = &l.matte {
            if m.source == l.name {
                return Err(invalid(
                    &format!("{f}.matte.source"),
                    format!("layer {:?} cannot be its own matte source", l.name),
                ));
            }
            if !has(&m.source) {
                return Err(invalid(
                    &format!("{f}.matte.source"),
                    format!(
                        "matte source layer {:?} is not in comp {:?} — state a layer name in this comp",
                        m.source, comp.name
                    ),
                ));
            }
        }
        if let CompKind::CompRef(target) = &l.kind
            && lookup(target).is_none()
        {
            return Err(invalid(
                &format!("{f}.kind"),
                format!(
                    "CompRef target comp {target:?} is not in the library — register it with CompLibrary::add, or name a registered comp"
                ),
            ));
        }
        if let Some(d) = l.depth {
            finite(format_args!("{f}.depth"), d)?;
        }
        if let Some(m) = l.transform4 {
            for (k, v) in m.iter().enumerate() {
                finite(format_args!("{f}.transform4[{k}]"), *v)?;
            }
            for k in [3usize, 7, 11] {
                if m[k].abs() > 1e-6 {
                    return Err(invalid(
                        &format!("{f}.transform4"),
                        format!(
                            "perspective term m[{k}] is {} (past 1e-6): v1 renders a transform4 by its 2D affine part and refuses perspective — state an affine 4×4, or defer the layer to a proper 3D step",
                            m[k]
                        ),
                    ));
                }
            }
        }
        validate_anim(&l.animation, &format!("{f}.animation"))?;
        validate_space(comp, l, &f)?;
        if let Some(m) = &l.matte
            && comp
                .layers
                .iter()
                .any(|o| o.name == m.source && o.kind.in_space())
        {
            return Err(invalid(
                &format!("{f}.matte.source"),
                "a light, mesh or extrusion has no picture to be a matte".into(),
            ));
        }
        if let Some(s) = l.motion_blur {
            if !s.span_secs.is_finite() || s.span_secs < 0.0 {
                return Err(invalid(
                    &format!("{f}.motion_blur.span_secs"),
                    format!("must be finite and at least 0, got {}", s.span_secs),
                ));
            }
            if !(1..=64).contains(&s.samples) {
                return Err(invalid(
                    &format!("{f}.motion_blur.samples"),
                    format!("must be within 1..=64, got {}", s.samples),
                ));
            }
        }
    }
    topo_order(comp)
}

/// What a layer states in three dimensions, and what a thing of the scene
/// itself does not take.
fn validate_space(comp: &Comp, l: &CompLayer, f: &str) -> Result<(), PixlError> {
    let sorted = |what: &str| match comp.ordering {
        LayerOrdering::DepthSorted => Ok(()),
        LayerOrdering::Painter => Err(invalid(
            &format!("{f}.{what}"),
            "only a scene has lights, shadows and solids: state ordering DepthSorted".into(),
        )),
    };
    let space = l.space.as_ref();
    if l.kind.in_space() {
        sorted("kind")?;
        let stated = [
            ("matte", l.matte.is_some()),
            ("motion_blur", l.motion_blur.is_some()),
            ("space.shading", space.is_some_and(|s| s.shading.is_some())),
            (
                "animation.opacity",
                matches!(l.animation.opacity, Some(Param::Animated(_))),
            ),
            (
                "expressions",
                l.expressions
                    .iter()
                    .any(|b| b.target == ParamTarget::Opacity),
            ),
        ];
        if let Some((what, _)) = stated.iter().find(|(_, is)| *is) {
            return Err(invalid(
                &format!("{f}.{what}"),
                "a light, mesh or extrusion has no picture for it to act on".into(),
            ));
        }
    }
    let Some(s) = space else {
        return Ok(());
    };
    if s.shading.is_some() {
        sorted("space.shading")?;
    }
    if s.shadow.is_some() {
        sorted("space.shadow")?;
    }
    if (l.transform4.is_some() || s.transform4.is_some())
        && (s.depth.is_some() || s.tilt_degrees.is_some())
    {
        return Err(invalid(
            &format!("{f}.space"),
            "a transform4 states the whole pose: state depth and tilt in it".into(),
        ));
    }
    let f = format!("{f}.space");
    match &s.depth {
        None => {}
        Some(Param::Constant(v)) => finite(format_args!("{f}.depth"), *v)?,
        Some(Param::Animated(t)) => {
            track_times(t, &format!("{f}.depth"))?;
            for (i, k) in t.keys.iter().enumerate() {
                finite(format_args!("{f}.depth.keys[{i}].value"), k.value)?;
            }
        }
    }
    let tilts: Vec<[f32; 2]> = match &s.tilt_degrees {
        None => Vec::new(),
        Some(Param::Constant(v)) => vec![*v],
        Some(Param::Animated(t)) => {
            track_times(t, &format!("{f}.tilt_degrees"))?;
            t.keys.iter().map(|k| k.value).collect()
        }
    };
    for v in tilts.into_iter().flatten() {
        finite(format_args!("{f}.tilt_degrees"), v)?;
    }
    if let Some(t) = &s.transform4 {
        track_times(t, &format!("{f}.transform4"))?;
        for (i, k) in t.keys.iter().enumerate() {
            let at = format!("{f}.transform4.keys[{i}].value");
            for (j, v) in k.value.iter().enumerate() {
                finite(format_args!("{at}[{j}]"), *v)?;
            }
            if [3, 7, 11].iter().any(|&j: &usize| k.value[j].abs() > 1e-6) {
                return Err(invalid(
                    &at,
                    "perspective terms (m[3], m[7], m[11]) must be 0".into(),
                ));
            }
        }
    }
    Ok(())
}

/// A track's keys: at least one, their times real and strictly increasing.
fn track_times<T>(tr: &Track<T>, field: &str) -> Result<(), PixlError>
where
    T: Lerp,
{
    if tr.keys.is_empty() {
        return Err(invalid(
            field,
            "an animated track needs at least one key — state Constant for a fixed value"
                .into(),
        ));
    }
    for (i, k) in tr.keys.iter().enumerate() {
        if k.at.timescale == 0 {
            return Err(invalid(
                &format!("{field}.keys[{i}].at"),
                "timescale must be greater than 0".into(),
            ));
        }
        if i > 0 && k.at <= tr.keys[i - 1].at {
            return Err(invalid(
                &format!("{field}.keys[{i}].at"),
                "key times must be strictly increasing".into(),
            ));
        }
    }
    Ok(())
}

pub(crate) fn validate_anim(a: &AnimLayer, field: &str) -> Result<(), PixlError> {
    if let Some(p) = &a.opacity {
        match p {
            Param::Constant(v) => {
                if !v.is_finite() || !(0.0..=1.0).contains(v) {
                    return Err(invalid(
                        &format!("{field}.opacity"),
                        format!("must be finite and within 0..=1, got {v}"),
                    ));
                }
            }
            Param::Animated(tr) => {
                track_times(tr, &format!("{field}.opacity"))?;
                for (i, k) in tr.keys.iter().enumerate() {
                    if !k.value.is_finite() || !(0.0..=1.0).contains(&k.value) {
                        return Err(invalid(
                            &format!("{field}.opacity.keys[{i}].value"),
                            format!("must be finite and within 0..=1, got {}", k.value),
                        ));
                    }
                }
            }
        }
    }
    for (name, p) in [("offset", a.offset.as_ref()), ("scale", a.scale.as_ref())] {
        let Some(p) = p else { continue };
        let check2 = |field: &str, v: [f32; 2], is_scale: bool| -> Result<(), PixlError> {
            for (j, x) in v.iter().enumerate() {
                if !x.is_finite() || (is_scale && *x == 0.0) {
                    return Err(invalid(
                        &format!("{field}[{j}]"),
                        format!("must be finite{}", if is_scale { " and not 0" } else { "" }),
                    ));
                }
            }
            Ok(())
        };
        match p {
            Param::Constant(v) => check2(&format!("{field}.{name}"), *v, name == "scale")?,
            Param::Animated(tr) => {
                track_times(tr, &format!("{field}.{name}"))?;
                for (i, k) in tr.keys.iter().enumerate() {
                    check2(
                        &format!("{field}.{name}.keys[{i}].value"),
                        k.value,
                        name == "scale",
                    )?;
                }
            }
        }
    }
    if let Some(p) = &a.rotation_degrees {
        match p {
            Param::Constant(v) => finite(format_args!("{field}.rotation_degrees"), *v)?,
            Param::Animated(tr) => {
                track_times(tr, &format!("{field}.rotation_degrees"))?;
                for (i, k) in tr.keys.iter().enumerate() {
                    finite(
                        format_args!("{field}.rotation_degrees.keys[{i}].value"),
                        k.value,
                    )?;
                }
            }
        }
    }
    Ok(())
}

/// Layer dependencies in `comp`: parent, matte source, and
/// `layer:<name>.opacity` expression references (self-references excluded:
/// they read the layer's own current value).
fn layer_deps(comp: &Comp, i: usize) -> Vec<usize> {
    let l = &comp.layers[i];
    let idx = |n: &str| comp.layers.iter().position(|x| x.name == n);
    let mut deps = Vec::new();
    if let Some(p) = &l.parent
        && let Some(j) = idx(p)
    {
        deps.push(j);
    }
    if let Some(m) = &l.matte
        && let Some(j) = idx(&m.source)
    {
        deps.push(j);
    }
    for b in &l.expressions {
        for name in expr_layer_refs(&b.expr) {
            if name != l.name
                && let Some(j) = idx(&name)
            {
                deps.push(j);
            }
        }
    }
    deps.sort_unstable();
    deps.dedup();
    deps
}

pub(crate) fn expr_layer_refs(expr: &str) -> Vec<String> {
    let mut out = Vec::new();
    let bytes = expr.as_bytes();
    let mut i = 0;
    while i + 6 <= bytes.len() {
        // By bytes: `i` may lie inside a character.
        if &bytes[i..i + 6] == b"layer:" {
            let start = i + 6;
            let mut j = start;
            while j < bytes.len()
                && (bytes[j].is_ascii_alphanumeric() || bytes[j] == b'_' || bytes[j] == b'-')
            {
                j += 1;
            }
            if j > start {
                out.push(expr[start..j].to_string());
            }
            i = j.max(i + 6);
        } else {
            i += 1;
        }
    }
    out
}

/// Kahn's algorithm, stable in painting order. A cycle is refused by
/// `graph`, spelled `a -> b -> a` over layer names.
pub(crate) fn topo_order(comp: &Comp) -> Result<Vec<usize>, PixlError> {
    let n = comp.layers.len();
    let deps: Vec<Vec<usize>> = (0..n).map(|i| layer_deps(comp, i)).collect();
    let mut done = vec![false; n];
    let mut order = Vec::with_capacity(n);
    while order.len() < n {
        let mut progressed = false;
        for i in 0..n {
            if !done[i] && deps[i].iter().all(|&d| done[d]) {
                done[i] = true;
                order.push(i);
                progressed = true;
            }
        }
        if !progressed {
            break;
        }
    }
    if order.len() == n {
        return Ok(order);
    }
    // Walk dependencies inside the remainder until a name repeats: that
    // repeat is the cycle, in edge order.
    let rem: HashSet<usize> = (0..n).filter(|&i| !done[i]).collect();
    let mut path: Vec<usize> = Vec::new();
    let mut cur = *rem.iter().min().unwrap_or(&0);
    let cycle: Vec<String> = loop {
        if let Some(p) = path.iter().position(|&x| x == cur) {
            let mut names: Vec<String> = path[p..]
                .iter()
                .map(|&x| comp.layers[x].name.clone())
                .collect();
            names.push(comp.layers[cur].name.clone());
            break names;
        }
        path.push(cur);
        match deps[cur].iter().find(|d| rem.contains(d)) {
            Some(&d) => cur = d,
            None => {
                let mut names: Vec<String> =
                    path.iter().map(|&x| comp.layers[x].name.clone()).collect();
                names.push(comp.layers[path[0]].name.clone());
                break names;
            }
        }
    };
    Err(invalid(
        "graph",
        format!(
            "layer dependency cycle in comp {:?}: {} — break the cycle by removing a parent, matte or layer: expression edge",
            comp.name,
            cycle.join(" -> ")
        ),
    ))
}

/// The deepest CompRef nesting under a root comp.
pub(crate) const MAX_COMP_DEPTH: usize = 16;

/// The comp a CompRef's `name` means: the library's, else the root itself.
fn named<'a>(root: &'a Comp, library: &'a CompLibrary, name: &str) -> Option<&'a Comp> {
    library
        .get(name)
        .or_else(|| (name == root.name).then_some(root))
}

/// The walk down the CompRefs.
struct Walk<'a> {
    root: &'a Comp,
    library: &'a CompLibrary,
    /// The names from the root to here.
    stack: Vec<&'a str>,
    /// `None` while a comp is on the stack; then how many levels nest under
    /// it, and its layers counted once per reference.
    seen: HashMap<&'a str, Option<(usize, u64)>>,
}

impl<'a> Walk<'a> {
    fn too_deep(&self, target: &str) -> PixlError {
        invalid(
            "graph",
            format!(
                "comp nesting past {MAX_COMP_DEPTH} levels: {} -> {target} — flatten the CompRef chain",
                self.stack.join(" -> ")
            ),
        )
    }

    fn visit(&mut self, name: &'a str, comp: &'a Comp) -> Result<(usize, u64), PixlError> {
        self.seen.insert(name, None);
        self.stack.push(name);
        let (root, library) = (self.root, self.library);
        validate_comp(comp, &|n| named(root, library, n))?;
        let mut height = 0;
        let mut layers = comp.layers.len() as u64;
        for l in &comp.layers {
            let CompKind::CompRef(target) = &l.kind else {
                continue;
            };
            let below = match self.seen.get(target.as_str()).copied() {
                Some(None) => {
                    let p = self.stack.iter().position(|n| n == target).unwrap_or(0);
                    let mut cycle = self.stack[p..].to_vec();
                    cycle.push(target);
                    return Err(invalid(
                        "graph",
                        format!(
                            "comp dependency cycle: {} — break the cycle by removing a CompRef",
                            cycle.join(" -> ")
                        ),
                    ));
                }
                Some(Some(done)) => done,
                None => {
                    // Refused before going down: the walk is a recursion.
                    if self.stack.len() > MAX_COMP_DEPTH {
                        return Err(self.too_deep(target));
                    }
                    let Some(inner) = named(root, library, target) else {
                        continue; // validate_comp already refused it
                    };
                    self.visit(target, inner)?
                }
            };
            if self.stack.len() + below.0 > MAX_COMP_DEPTH {
                return Err(self.too_deep(target));
            }
            height = height.max(below.0 + 1);
            layers = layers.saturating_add(below.1);
        }
        self.stack.pop();
        self.seen.insert(name, Some((height, layers)));
        Ok((height, layers))
    }
}

/// Validate the root comp and every comp reachable from it through CompRefs,
/// and refuse a comp-level cycle or nesting past [`MAX_COMP_DEPTH`] by
/// `graph`. Returns how many layers there are with every nested comp counted
/// at every reference.
pub(crate) fn validate_graph(root: &Comp, library: &CompLibrary) -> Result<u64, PixlError> {
    let mut walk = Walk {
        root,
        library,
        stack: Vec::new(),
        seen: HashMap::new(),
    };
    walk.visit(&root.name, root).map(|(_, layers)| layers)
}

// ── Affine ─────────────────────────────────────────────────────────────────

// ── Evaluation ─────────────────────────────────────────────────────────────

// ── Nested comps ───────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::expr_layer_refs;

    #[test]
    fn layer_references_are_found_beside_multibyte_characters() {
        assert!(expr_layer_refs("time * 2 + é").is_empty());
        assert_eq!(expr_layer_refs("é + layer:a.opacity + é"), ["a"]);
    }
}
