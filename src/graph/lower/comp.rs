//! A [`Comp`] as a [`Graph`] (replaces `comp::render_comp`).
//!
//! Per layer, under `layers/<name>/`:
//!
//! - **Pose**: one `Constant` per animatable value (opacity, offset x/y,
//!   scale x/y, rotation); an animation is a `Curve::Keys` on `/value`
//!   (one converter, [`super::curve_from_track`]); each expression is a
//!   further `Constant` whose curve is a `Curve::Expr` over the previous
//!   value and the nodes it names (`opacity`, `index`, `audio`,
//!   `layer:<name>.opacity`), applied in the stated order.
//! - **Transform**: `Transform3` nodes `offset`, `pose`, `scale` computing
//!   `parent · T(offset, depth) · T(anchor) · Rz(θ) · T(−anchor) · S`
//!   (exactly `LayerTransform`'s `R(θ)(p·scale − anchor) + anchor +
//!   offset`), chained through the `parent` port (a Null is just these); a
//!   stored `transform4` is a `Matrix4` instead of the three.
//! - **Picture**: the layer's source (a document layer's content, or a
//!   `Subgraph` of the nested comp), a `Place` through the transform (with
//!   the comp camera when stated: a `Camera` node, perspective, its eye at
//!   the canvas-frame point `(w/2 + x, h/2 + y, z − focal_px)` looking into
//!   the screen, so depth parallaxes and perspective is true), an optional
//!   per-layer `ShutterIntegrate`.
//! - **Ordering** (`Comp::ordering`): `Painter` composites in list order
//!   as below; `DepthSorted` makes every painting layer a
//!   `SceneImagePlane` (unlit, its opacity on the plane) at its world pose,
//!   merges them and draws one `SceneRender` through the comp's camera or,
//!   without one, the orthographic camera that frames the canvas: layers
//!   are sorted per sample by depth and intersect. Where a layer has a
//!   matte, a mask, a blend or a shutter, each plane is a `SceneDeep` of its
//!   own instead, blurred by `DeepShutter`, given its blend and coverage by
//!   `DeepLayer`, and one `DeepFlatten` composites them all by depth.
//! - **Three dimensions**: `space` adds curves for depth (`offset`), tilt
//!   (`pose`) and the 4×4 (`Matrix4`), the plane's shading, and a
//!   `SceneShadow` for its shadow role. A light, mesh or extrusion is a
//!   `SceneLight`, `SceneMesh` or `SceneExtrude` under `pose · C` (`C` =
//!   `CANVAS_TO_WORLD`) and then `SceneTransform(C)`, so its world pose is
//!   `C · pose · C`. Lights join every scene drawn. The camera and its cuts
//!   are [`super::comp_camera`]'s.
//! - **Composite**: over everything below with the layer's blend and
//!   opacity; a track matte is the matte layer's placed picture as a
//!   `Plane` (`AlphaToPlane`, or `LumaToPlane` with PixlRGB's luma
//!   weights; `PlaneInvert` for the inverted modes) on the `mask` port,
//!   intersected with the layer's own mask. A matte source paints nothing.
//!
//! Floats all the way: no PNG bridge, nothing rounds. Every document layer
//! kind lowers through `document::layer_content_to_nodes` (its styles,
//! liquify and warp grid included; the layer's mask, opacity and blend are
//! the comp's own); an erase or adjustment layer rewrites a backdrop and is
//! refused by `layers[i].kind`. The output `"image"` is the comp's canvas
//! (a `Crop`: layers that hang over the edge are cut).

use std::collections::HashMap;

use super::comp_camera::camera_nodes;
use super::document::{layer_content_to_nodes, layer_span, text_outline};
use super::master::{GraphMaster, graph_with_master};
use super::{LowerBuilder, curve_from_track, leaf, param_curve};
use crate::color::grade::Blend;
use crate::color::mask::MaskMode;
use crate::comp::{
    Camera, CameraCut, Comp, CompKind, CompLayer, CompLibrary, LayerOrdering, MatteMode, Outline,
    ParamTarget,
};
use crate::document::DocumentLayerKind;
use crate::error::PixlError;
use crate::graph::curve::Curve;
use crate::graph::nodes::{
    audio::{audio_level::AudioLevel, audio_source::AudioSource},
    comp::{alpha_to_plane::AlphaToPlane, luma_to_plane::LumaToPlane, matrix4::Matrix4},
    composite::Composite,
    constant::Constant,
    crop::Crop,
    document::path_literal::PathLiteral,
    deep::{
        deep_flatten::DeepFlatten, deep_layer::DeepLayer, deep_merge::DeepMerge,
        deep_shutter::DeepShutter, scene_deep::SceneDeep,
    },
    place::Place,
    planes::plane_combine::PlaneCombine,
    planes::plane_invert::PlaneInvert,
    scene::{
        camera::Camera as CameraNode, raster::SamplePattern, reflections::Reflections,
        scene_extrude::SceneExtrude, scene_image_plane::SceneImagePlane, scene_light::SceneLight,
        scene_merge::SceneMerge, scene_mesh::SceneMesh, scene_render::SceneRender,
        scene_shadow::SceneShadow, scene_transform::SceneTransform, shadow::Shadows,
    },
    solid::Solid,
    subgraph::Subgraph,
    text::text_layout::Frame,
    time::shutter_integrate::ShutterIntegrate,
    transform3::Transform3,
};
use crate::graph::value::{
    CANVAS_TO_WORLD, DepthOfField, OrthographicDepth, Projection, Shading,
};
use crate::graph::{ColourState, Graph, NodeKind, Rect, Referred, Uid};
use crate::request::Resampler;
use crate::text::layout::{Alignment, LineHeight};
use crate::video::{Lerp, Param, Track};

/// What a comp's lowering is told besides the comp: the camera of the
/// render (`None`: orthographic, depth ignored) and the audio the
/// `audio` expression variable reads (a key of `Resources::audio_sources`;
/// render with `RenderSpan::Interval { duration: 0.1 }`, the level's window).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CompOptions {
    /// The camera the layers' depth is seen through.
    pub camera: Option<Camera>,
    /// A key of `Resources::audio_sources` for the `audio` expression variable; `None` for none.
    pub audio: Option<String>,
    /// The master the comp's picture goes through
    /// ([`super::master::graph_with_master`]); `None` for none. A nested
    /// comp is not mastered on its own.
    pub master: Option<GraphMaster>,
    /// The cameras that take over from `camera` at stated times (needs one);
    /// at most 15, each with a lens of the same samples or none with one.
    pub cuts: Option<Vec<CameraCut>>,
    /// The maps the lights of a `DepthSorted` comp cast shadows by; `None`
    /// casts none. Refused where a layer has a matte, mask, blend or shutter:
    /// those are drawn one by one and see no other's shadow.
    pub shadows: Option<Shadows>,
}

/// The most layers one lowering makes, a nested comp's counted at every
/// reference (each makes its own nodes).
const MAX_LOWERED_LAYERS: u64 = 1 << 16;

/// `comp` as a graph with one output, `"image"`. Nested comps come from
/// `library`. Ids derive from `namespace`. Refusals name the comp's
/// fields (`layers[i].parent`, …). The comp and every comp under it are
/// checked first, as `export_lottie` checks them: a cycle of comps, parents,
/// mattes or expressions is refused by `graph`, as are nesting past 16 and
/// more than 65536 layers with nested comps counted at every reference.
pub fn graph_from_comp(
    comp: &Comp,
    library: &CompLibrary,
    namespace: Uid,
) -> Result<Graph, PixlError> {
    graph_from_comp_with(
        comp,
        library,
        namespace,
        &CompOptions {
            camera: None,
            audio: None,
            master: None,
            cuts: None,
            shadows: None,
        },
    )
}

/// [`graph_from_comp`] with a camera and an audio source.
pub fn graph_from_comp_with(
    comp: &Comp,
    library: &CompLibrary,
    namespace: Uid,
    options: &CompOptions,
) -> Result<Graph, PixlError> {
    let layers = crate::comp::validate_graph(comp, library)?;
    if layers > MAX_LOWERED_LAYERS {
        return Err(PixlError::invalid(
            "graph",
            format!(
                "{layers} layers with every nested comp counted at every reference, more than {MAX_LOWERED_LAYERS}"
            ),
        ));
    }
    if options.camera.is_none() && options.cuts.is_some() {
        return Err(PixlError::invalid(
            "options.cuts",
            "cuts take over from a camera: state camera",
        ));
    }
    // A thin lens is a scene camera's: `Place` is a pinhole.
    let lens = options.camera.iter().chain(
        options
            .cuts
            .iter()
            .flatten()
            .map(|c| &c.camera),
    );
    if comp.ordering == LayerOrdering::Painter
        && lens
            .map(|c| c.depth_of_field)
            .any(|d| matches!(d, Some(DepthOfField::ThinLens { .. })))
    {
        return Err(PixlError::invalid(
            "options.camera.depth_of_field",
            "only a scene is seen through a lens: state ordering DepthSorted",
        ));
    }
    let graph = lower(
        comp,
        library,
        namespace,
        options,
        &mut vec![comp.name.clone()],
    )?;
    match &options.master {
        Some(master) => graph_with_master(graph, "image", namespace, master),
        None => Ok(graph),
    }
}

const DISPLAY: ColourState = ColourState {
    headroom_nits: None,
    referred: Referred::Display,
    unbounded: false,
};

/// The six animatable values of a layer, in `ParamTarget` order.
const TARGETS: [(ParamTarget, &str); 6] = [
    (ParamTarget::Opacity, "opacity"),
    (ParamTarget::OffsetX, "offset_x"),
    (ParamTarget::OffsetY, "offset_y"),
    (ParamTarget::ScaleX, "scale_x"),
    (ParamTarget::ScaleY, "scale_y"),
    (ParamTarget::Rotation, "rotation"),
];

struct Lowering<'a> {
    b: LowerBuilder,
    comp: &'a Comp,
    options: &'a CompOptions,
    index: HashMap<&'a str, usize>,
    /// Each layer's six scalar nodes, once built.
    poses: HashMap<usize, [Uid; 6]>,
    /// Layers being built (a reference cycle).
    building: Vec<usize>,
    worlds: HashMap<usize, Uid>,
    placed: HashMap<usize, Option<Uid>>,
    audio: Option<Uid>,
    /// The `CANVAS_TO_WORLD` transform, once a solid has asked for it.
    frame: Option<Uid>,
}

fn lower(
    comp: &Comp,
    library: &CompLibrary,
    namespace: Uid,
    options: &CompOptions,
    stack: &mut Vec<String>,
) -> Result<Graph, PixlError> {
    let mut index = HashMap::new();
    for (i, l) in comp.layers.iter().enumerate() {
        if l.name.is_empty() || index.insert(l.name.as_str(), i).is_some() {
            return Err(PixlError::invalid(
                &format!("layers[{i}].name"),
                "layer names are the graph's keys: non-empty and unique within the comp",
            ));
        }
    }
    for (i, l) in comp.layers.iter().enumerate() {
        for (field, name) in [
            ("parent", l.parent.as_deref()),
            ("matte.source", l.matte.as_ref().map(|m| m.source.as_str())),
        ] {
            if let Some(n) = name.filter(|n| !index.contains_key(n)) {
                return Err(PixlError::invalid(
                    &format!("layers[{i}].{field}"),
                    format!("no layer named {n:?} in comp {:?}", comp.name),
                ));
            }
        }
    }
    let mut lw = Lowering {
        b: LowerBuilder::new(namespace),
        comp,
        options,
        index,
        poses: HashMap::new(),
        building: Vec::new(),
        worlds: HashMap::new(),
        placed: HashMap::new(),
        audio: None,
        frame: None,
    };
    let canvas = Rect::new(0, 0, comp.width, comp.height);
    let mut acc = lw.b.add(
        "canvas",
        NodeKind::Solid(Solid {
            rect: canvas,
            rgb: [0.0; 3],
            alpha: 0.0,
            colour: DISPLAY,
        }),
        &[],
        Vec::new(),
    );
    let camera = match &options.camera {
        Some(first) => Some(camera_nodes(
            &mut lw.b,
            first,
            options.cuts.as_deref().unwrap_or(&[]),
            (comp.width, comp.height),
        )?),
        None => None,
    };
    let sources: Vec<&str> = comp
        .layers
        .iter()
        .filter_map(|l| l.matte.as_ref().map(|m| m.source.as_str()))
        .collect();
    let mut planes = Vec::new();
    let mut lights = Vec::new();
    for (i, layer) in comp.layers.iter().enumerate() {
        // Every layer's transform and pose exist for its children even
        // when it paints nothing.
        lw.world(i)?;
        if matches!(layer.kind, CompKind::Null) || sources.contains(&layer.name.as_str()) {
            continue;
        }
        let enabled = layer.enabled
            && match &layer.kind {
                CompKind::Document(dl) => dl.enabled,
                CompKind::Null
                | CompKind::CompRef(_)
                | CompKind::Light(_)
                | CompKind::Mesh(_)
                | CompKind::Extrude { .. } => true,
            };
        match comp.ordering {
            LayerOrdering::Painter => {
                let Some(placed) = lw.place(i, camera, library, stack)? else {
                    continue;
                };
                if !enabled {
                    continue;
                }
                acc = lw.paint(i, acc, placed, camera, library, stack)?;
            }
            LayerOrdering::DepthSorted => {
                if !enabled {
                    continue;
                }
                match &layer.kind {
                    CompKind::Light(_) => lights.extend(lw.solid(i)?),
                    CompKind::Mesh(_) | CompKind::Extrude { .. } => {
                        planes.extend(lw.solid(i)?.map(|p| (i, p)));
                    }
                    CompKind::Document(_) | CompKind::Null | CompKind::CompRef(_) => {
                        planes.extend(lw.plane(i, library, stack)?.map(|p| (i, p)));
                    }
                }
            }
        }
    }
    match comp.ordering {
        LayerOrdering::Painter => {}
        LayerOrdering::DepthSorted => {
            let camera = match camera {
                Some(c) => c,
                None => lw.canvas_camera(),
            };
            acc = if planes.iter().any(|(i, _)| lw.stands_apart(*i)) {
                if options.shadows.is_some() {
                    return Err(PixlError::invalid(
                        "options.shadows",
                        "a layer with a matte, mask, blend or shutter draws each layer by itself, where none sees another's shadow",
                    ));
                }
                lw.deep(&planes, &lights, acc, camera, library, stack)?
            } else {
                lw.one_scene(&planes, &lights, acc, camera)
            };
        }
    }
    // Layers may hang over the canvas; the comp's picture is the canvas.
    let framed = lw.b.add(
        "frame",
        NodeKind::Crop(Crop { rect: canvas }),
        &[("image", acc)],
        Vec::new(),
    );
    Ok(lw.b.finish(&[("image", framed)]))
}

/// The track of an `Animated` override (a `Constant` leaves the wrapped
/// value alone).
fn animated<T: Lerp>(param: &Option<Param<T>>) -> Option<&Track<T>> {
    match param {
        Some(Param::Animated(t)) => Some(t),
        Some(Param::Constant(_)) | None => None,
    }
}

impl<'a> Lowering<'a> {
    fn path(&self, i: usize) -> String {
        format!("layers/{}", self.comp.layers[i].name)
    }

    /// The orthographic camera that frames the canvas: `height` the canvas
    /// height, at the world point `(w/2, −h/2, 0)` (the canvas centre),
    /// every depth drawn. Through it an image plane at the identity pose is
    /// the picture itself.
    fn canvas_camera(&mut self) -> Uid {
        let (w, h) = (f64::from(self.comp.width), f64::from(self.comp.height));
        let pose = self.b.add(
            "camera/canvas/pose",
            NodeKind::Transform3(Transform3 {
                translate: [w / 2.0, -h / 2.0, 0.0],
                rotate: [0.0; 3],
                scale: [1.0; 3],
                anchor: [0.0; 3],
            }),
            &[],
            Vec::new(),
        );
        self.b.add(
            "camera/canvas",
            NodeKind::Camera(CameraNode {
                projection: Projection::Orthographic {
                    height: h,
                    depth: OrthographicDepth::Unclipped,
                },
                depth_of_field: DepthOfField::Off,
                frame: Rect::new(0, 0, self.comp.width, self.comp.height),
            }),
            &[("transform", pose)],
            Vec::new(),
        )
    }

    /// A `Constant` named `path` holding `value`, animated by `curve`.
    fn scalar(&mut self, path: &str, value: f64, curve: Option<Curve>) -> Uid {
        self.b.add(
            path,
            NodeKind::Constant(Constant { value }),
            &[],
            curve.map(|c| vec![leaf("/value", c)]).unwrap_or_default(),
        )
    }

    fn audio_node(&mut self) -> Uid {
        if let Some(u) = self.audio {
            return u;
        }
        let u = match &self.options.audio {
            Some(key) => {
                let src = self.b.add(
                    "audio/source",
                    NodeKind::AudioSource(AudioSource {
                        key: key.clone(),
                        window: None,
                    }),
                    &[],
                    Vec::new(),
                );
                self.b.add(
                    "audio/level",
                    NodeKind::AudioLevel(AudioLevel { window: 0.1 }),
                    &[("audio", src)],
                    Vec::new(),
                )
            }
            None => self.scalar("audio/level", 0.0, None),
        };
        self.audio = Some(u);
        u
    }

    /// The layer's six scalars after its animation and expressions.
    fn pose(&mut self, i: usize) -> Result<[Uid; 6], PixlError> {
        if let Some(p) = self.poses.get(&i) {
            return Ok(*p);
        }
        if self.building.contains(&i) {
            let names: Vec<&str> = self
                .building
                .iter()
                .skip_while(|j| **j != i)
                .map(|j| self.comp.layers[*j].name.as_str())
                .collect();
            return Err(PixlError::invalid(
                &format!("layers[{i}].expressions"),
                format!(
                    "expressions reference each other in a cycle: {} -> {}",
                    names.join(" -> "),
                    self.comp.layers[i].name
                ),
            ));
        }
        self.building.push(i);
        let layer = &self.comp.layers[i];
        let p = self.path(i);
        let base = match &layer.kind {
            CompKind::Document(dl) => [
                f64::from(dl.opacity),
                f64::from(dl.transform.offset[0]),
                f64::from(dl.transform.offset[1]),
                f64::from(dl.transform.scale[0]),
                f64::from(dl.transform.scale[1]),
                f64::from(dl.transform.rotation_degrees),
            ],
            CompKind::Null
            | CompKind::CompRef(_)
            | CompKind::Light(_)
            | CompKind::Mesh(_)
            | CompKind::Extrude { .. } => [1.0, 0.0, 0.0, 1.0, 1.0, 0.0],
        };
        let a = &layer.animation;
        // Only Animated overrides; a Constant leaves the wrapped value.
        let f = |what: &str| format!("layers[{i}].animation.{what}");
        let mut curves: Vec<Option<Curve>> = Vec::with_capacity(6);
        curves.push(
            animated(&a.opacity)
                .map(|t| curve_from_track(t, |v| f64::from(*v), &f("opacity")))
                .transpose()?,
        );
        for c in 0..2 {
            curves.push(
                animated(&a.offset)
                    .map(|t| curve_from_track(t, |v| f64::from(v[c]), &f("offset")))
                    .transpose()?,
            );
        }
        for c in 0..2 {
            curves.push(
                animated(&a.scale)
                    .map(|t| curve_from_track(t, |v| f64::from(v[c]), &f("scale")))
                    .transpose()?,
            );
        }
        curves.push(
            animated(&a.rotation_degrees)
                .map(|t| curve_from_track(t, |v| f64::from(*v), &f("rotation_degrees")))
                .transpose()?,
        );
        let mut cur = [Uid(0); 6];
        for (k, (_, name)) in TARGETS.iter().enumerate() {
            cur[k] = self.scalar(&format!("{p}/{name}"), base[k], curves[k].take());
        }
        let mut index_node = None;
        for (bi, binding) in self.comp.layers[i].expressions.iter().enumerate() {
            let target = TARGETS
                .iter()
                .position(|(t, _)| *t == binding.target)
                .ok_or_else(|| {
                    PixlError::invariant("comp", "an expression targets no known value")
                })?;
            let mut inputs = vec![("opacity".to_string(), cur[0])];
            if binding.expr.contains("index") {
                let u = *index_node
                    .get_or_insert_with(|| self.scalar(&format!("{p}/index"), i as f64, None));
                inputs.push(("index".to_string(), u));
            }
            if binding.expr.contains("audio") {
                let u = self.audio_node();
                inputs.push(("audio".to_string(), u));
            }
            for (j, other) in self.comp.layers.iter().enumerate() {
                let var = format!("layer:{}.opacity", other.name);
                if !binding.expr.contains(&var) {
                    continue;
                }
                let from = if j == i { cur[0] } else { self.pose(j)?[0] };
                inputs.push((var, from));
            }
            let source = match binding.target {
                ParamTarget::Opacity => format!("clamp(({}), 0, 1)", binding.expr),
                ParamTarget::OffsetX
                | ParamTarget::OffsetY
                | ParamTarget::ScaleX
                | ParamTarget::ScaleY
                | ParamTarget::Rotation => binding.expr.clone(),
            };
            cur[target] = self.scalar(
                &format!("{p}/{}/expr{bi}", TARGETS[target].1),
                base[target],
                Some(Curve::Expr {
                    source,
                    seed: i as u32,
                    inputs,
                }),
            );
        }
        self.building.pop();
        self.poses.insert(i, cur);
        Ok(cur)
    }

    /// The layer's world transform node (its parents' composed).
    fn world(&mut self, i: usize) -> Result<Uid, PixlError> {
        if let Some(w) = self.worlds.get(&i) {
            return Ok(*w);
        }
        let layer: &CompLayer = &self.comp.layers[i];
        let mut chain = vec![i];
        let mut at = layer.parent.as_deref();
        while let Some(name) = at {
            let j = self.index[name];
            if chain.contains(&j) {
                return Err(PixlError::invalid(
                    &format!("layers[{i}].parent"),
                    format!("parents form a cycle through {name:?}"),
                ));
            }
            chain.push(j);
            at = self.comp.layers[j].parent.as_deref();
        }
        let mut parent: Option<Uid> = None;
        for &j in chain.iter().rev() {
            parent = Some(match self.worlds.get(&j) {
                Some(w) => *w,
                None => {
                    let w = self.local(j, parent)?;
                    self.worlds.insert(j, w);
                    w
                }
            });
        }
        parent.ok_or_else(|| PixlError::invariant("comp", "an empty parent chain"))
    }

    /// Layer `i`'s transform nodes under `parent`; the last is its world.
    fn local(&mut self, i: usize, parent: Option<Uid>) -> Result<Uid, PixlError> {
        let layer = &self.comp.layers[i];
        let p = self.path(i);
        let from: Vec<(&str, Uid)> = parent.map(|u| ("parent", u)).into_iter().collect();
        let space = layer.space.as_ref();
        let field = format!("layers[{i}].space");
        // A 4×4 over time takes the stored one's place.
        let track = space.and_then(|s| s.transform4.as_ref());
        if let Some(m) = track
            .and_then(|t| t.keys.first())
            .map(|k| k.value)
            .or(layer.transform4)
        {
            let curves = track
                .map(|t| {
                    (0..16)
                        .map(|k| {
                            let at = format!("{field}.transform4");
                            let curve = curve_from_track(t, |m| f64::from(m[k]), &at)?;
                            Ok(leaf(&format!("/matrix/{k}"), curve))
                        })
                        .collect::<Result<Vec<_>, PixlError>>()
                })
                .transpose()?
                .unwrap_or_default();
            return Ok(self.b.add(
                &format!("{p}/transform4"),
                NodeKind::Matrix4(Matrix4 {
                    matrix: m.map(f64::from),
                }),
                &from,
                curves,
            ));
        }
        let [_, ox, oy, sx, sy, rot] = {
            let s = self.pose(i)?;
            [s[0], s[1], s[2], s[3], s[4], s[5]]
        };
        let anchor = match &layer.kind {
            CompKind::Document(dl) => dl.transform.anchor.map(f64::from),
            CompKind::Null
            | CompKind::CompRef(_)
            | CompKind::Light(_)
            | CompKind::Mesh(_)
            | CompKind::Extrude { .. } => [0.0; 2],
        };
        let deep =
            self.options.camera.is_some() || self.comp.ordering == LayerOrdering::DepthSorted;
        let depth = if deep {
            f64::from(layer.depth.unwrap_or(0.0))
        } else {
            0.0
        };
        let mut moved = vec![
            leaf("/translate/0", Curve::Driven(ox)),
            leaf("/translate/1", Curve::Driven(oy)),
        ];
        if let Some(d) = space.and_then(|s| s.depth.as_ref()).filter(|_| deep) {
            let curve = param_curve(d, |v| f64::from(*v), &format!("{field}.depth"))?;
            moved.push(leaf("/translate/2", curve));
        }
        let mut turned = vec![leaf("/rotate/2", Curve::Driven(rot))];
        if let Some(t) = space.and_then(|s| s.tilt_degrees.as_ref()) {
            for k in 0..2 {
                let at = format!("{field}.tilt_degrees");
                let curve = param_curve(t, |v| f64::from(v[k]), &at)?;
                turned.push(leaf(&format!("/rotate/{k}"), curve));
            }
        }
        let flat = |translate: [f64; 3], scale: [f64; 3]| Transform3 {
            translate,
            rotate: [0.0; 3],
            scale,
            anchor: [0.0; 3],
        };
        let offset = self.b.add(
            &format!("{p}/offset"),
            NodeKind::Transform3(flat([0.0, 0.0, depth], [1.0; 3])),
            &from,
            moved,
        );
        let pose = self.b.add(
            &format!("{p}/pose"),
            NodeKind::Transform3(Transform3 {
                translate: [anchor[0], anchor[1], 0.0],
                rotate: [0.0; 3],
                scale: [1.0; 3],
                anchor: [0.0; 3],
            }),
            &[("parent", offset)],
            turned,
        );
        Ok(self.b.add(
            &format!("{p}/scale"),
            NodeKind::Transform3(flat([-anchor[0], -anchor[1], 0.0], [1.0; 3])),
            &[("parent", pose)],
            vec![
                leaf("/scale/0", Curve::Driven(sx)),
                leaf("/scale/1", Curve::Driven(sy)),
            ],
        ))
    }

    /// The layer's picture placed in the comp (`None` for a Null).
    fn place(
        &mut self,
        i: usize,
        camera: Option<Uid>,
        library: &CompLibrary,
        stack: &mut Vec<String>,
    ) -> Result<Option<Uid>, PixlError> {
        if let Some(p) = self.placed.get(&i) {
            return Ok(*p);
        }
        let Some(source) = self.source(i, library, stack)? else {
            self.placed.insert(i, None);
            return Ok(None);
        };
        let layer = &self.comp.layers[i];
        let p = self.path(i);
        let world = self.world(i)?;
        let mut inputs = vec![("image", source), ("transform", world)];
        inputs.extend(camera.map(|c| ("camera", c)));
        let mut placed = self.b.add(
            &format!("{p}/place"),
            NodeKind::Place(Place {
                resampler: Resampler::Bilinear,
            }),
            &inputs,
            Vec::new(),
        );
        if let Some(sh) = layer.motion_blur.filter(|s| s.samples > 1) {
            placed = self.b.add(
                &format!("{p}/shutter"),
                NodeKind::ShutterIntegrate(ShutterIntegrate {
                    span: sh.span_secs,
                    samples: sh.samples,
                }),
                &[("source", placed)],
                Vec::new(),
            );
        }
        self.placed.insert(i, Some(placed));
        Ok(Some(placed))
    }

    /// Whether layer `i` needs more than its plane in the scene: a matte, a
    /// mask, a blend or a shutter of its own.
    fn stands_apart(&self, i: usize) -> bool {
        let layer = &self.comp.layers[i];
        let own = match &layer.kind {
            CompKind::Document(dl) => dl.mask.is_some() || dl.blend != Blend::NORMAL,
            CompKind::Null
            | CompKind::CompRef(_)
            | CompKind::Light(_)
            | CompKind::Mesh(_)
            | CompKind::Extrude { .. } => false,
        };
        own || layer.matte.is_some() || layer.motion_blur.is_some_and(|s| s.samples > 1)
    }

    /// The planes and lights drawn as one scene over `under`.
    fn one_scene(
        &mut self,
        planes: &[(usize, Uid)],
        lights: &[Uid],
        under: Uid,
        camera: Uid,
    ) -> Uid {
        let inputs: Vec<(&str, Uid)> = planes
            .iter()
            .map(|(_, p)| *p)
            .chain(lights.iter().copied())
            .map(|p| ("scenes", p))
            .collect();
        let scene = self.b.add(
            "scene",
            NodeKind::SceneMerge(SceneMerge {}),
            &inputs,
            Vec::new(),
        );
        let render = self.b.add(
            "scene/render",
            NodeKind::SceneRender(SceneRender {
                antialiasing: SamplePattern::RotatedGrid4,
                shadows: self.options.shadows.unwrap_or(Shadows::None),
                reflections: Reflections::None,
                exposure_stops: 0.0,
                colour: DISPLAY,
            }),
            &[("scene", scene), ("camera", camera)],
            Vec::new(),
        );
        self.b.add(
            "scene/composite",
            NodeKind::Composite(Composite {
                blend: Blend::NORMAL,
                opacity: 1.0,
            }),
            &[("under", under), ("over", render)],
            Vec::new(),
        )
    }

    /// Each plane drawn deep under the scene's lights, blurred, matted and blended by itself, then all
    /// of them composited by depth over `under`. A document mask that reads a
    /// picture reads `under`: with depth deciding, no layer has one backdrop.
    fn deep(
        &mut self,
        planes: &[(usize, Uid)],
        lights: &[Uid],
        under: Uid,
        camera: Uid,
        library: &CompLibrary,
        stack: &mut Vec<String>,
    ) -> Result<Uid, PixlError> {
        let mut layers = Vec::with_capacity(planes.len());
        for (i, plane) in planes {
            let p = self.path(*i);
            let mut scene = *plane;
            if !lights.is_empty() {
                let inputs: Vec<(&str, Uid)> = std::iter::once(*plane)
                    .chain(lights.iter().copied())
                    .map(|u| ("scenes", u))
                    .collect();
                scene = self.b.add(
                    &format!("{p}/lit"),
                    NodeKind::SceneMerge(SceneMerge {}),
                    &inputs,
                    Vec::new(),
                );
            }
            let mut layer = self.b.add(
                &format!("{p}/deep"),
                NodeKind::SceneDeep(SceneDeep {
                    antialiasing: SamplePattern::RotatedGrid4,
                    shadows: Shadows::None,
                    reflections: Reflections::None,
                }),
                &[("scene", scene), ("camera", camera)],
                Vec::new(),
            );
            if let Some(sh) = self.comp.layers[*i].motion_blur.filter(|s| s.samples > 1) {
                layer = self.b.add(
                    &format!("{p}/shutter"),
                    NodeKind::DeepShutter(DeepShutter {
                        shutter: ShutterIntegrate {
                            span: sh.span_secs,
                            samples: sh.samples,
                        },
                    }),
                    &[("deep", layer)],
                    Vec::new(),
                );
            }
            let (blend, mask) = self.coverage(*i, under, Some(camera), library, stack)?;
            let mut inputs = vec![("deep", layer)];
            inputs.extend(mask.map(|m| ("mask", m)));
            layer = self.b.add(
                &format!("{p}/layer"),
                NodeKind::DeepLayer(DeepLayer {
                    blend,
                    opacity: 1.0,
                }),
                &inputs,
                Vec::new(),
            );
            layers.push(("deep", layer));
        }
        let merged = self.b.add(
            "scene/merge",
            NodeKind::DeepMerge(DeepMerge {}),
            &layers,
            Vec::new(),
        );
        Ok(self.b.add(
            "scene/flatten",
            NodeKind::DeepFlatten(DeepFlatten { colour: DISPLAY }),
            &[("deep", merged), ("under", under)],
            Vec::new(),
        ))
    }

    /// Layer `i` as an unlit image plane at its world pose, its opacity
    /// on the plane (`DepthSorted`); `None` for a layer with no picture.
    fn plane(
        &mut self,
        i: usize,
        library: &CompLibrary,
        stack: &mut Vec<String>,
    ) -> Result<Option<Uid>, PixlError> {
        let Some(source) = self.source(i, library, stack)? else {
            return Ok(None);
        };
        let p = self.path(i);
        let world = self.world(i)?;
        let opacity = self.pose(i)?[0];
        let shading = self.comp.layers[i].space.as_ref().and_then(|s| s.shading);
        let plane = self.b.add(
            &format!("{p}/plane"),
            NodeKind::SceneImagePlane(SceneImagePlane {
                resampler: Resampler::Bilinear,
                opacity: 1.0,
                shading: shading.unwrap_or(Shading::Unlit),
            }),
            &[("image", source), ("transform", world)],
            vec![leaf("/opacity", Curve::Driven(opacity))],
        );
        Ok(Some(self.shadowed(i, plane)))
    }

    /// `scene` with layer `i`'s shadow role, where it states one.
    fn shadowed(&mut self, i: usize, scene: Uid) -> Uid {
        let Some(shadow) = self.comp.layers[i].space.as_ref().and_then(|s| s.shadow) else {
            return scene;
        };
        self.b.add(
            &format!("{}/shadow", self.path(i)),
            NodeKind::SceneShadow(SceneShadow { shadow }),
            &[("scene", scene)],
            Vec::new(),
        )
    }

    /// Layer `i`'s light, mesh or extrusion as a scene at its world pose
    /// (`None` for a flat layer). The layer's pose is in the canvas frame and
    /// the scene's nodes in the world, so a node goes under `pose · C` and the
    /// scene then under `C`.
    fn solid(&mut self, i: usize) -> Result<Option<Uid>, PixlError> {
        let kind = &self.comp.layers[i].kind;
        if !kind.in_space() {
            return Ok(None);
        }
        let p = self.path(i);
        let world = self.world(i)?;
        let turn = || {
            NodeKind::Matrix4(Matrix4 {
                matrix: CANVAS_TO_WORLD,
            })
        };
        let local = self.b.add(
            &format!("{p}/local"),
            turn(),
            &[("parent", world)],
            Vec::new(),
        );
        let at = [("transform", local)];
        let made = match kind {
            CompKind::Light(light) => self.b.add(
                &format!("{p}/light"),
                NodeKind::SceneLight(SceneLight { light: *light }),
                &at,
                Vec::new(),
            ),
            CompKind::Mesh(mesh) => self.b.add(
                &format!("{p}/mesh"),
                NodeKind::SceneMesh(SceneMesh::clone(mesh)),
                &at,
                Vec::new(),
            ),
            CompKind::Extrude { outline, solid } => {
                let path = match outline {
                    Outline::Path(path) => self.b.add(
                        &format!("{p}/path"),
                        NodeKind::PathLiteral(PathLiteral { path: path.clone() }),
                        &[],
                        Vec::new(),
                    ),
                    Outline::Text {
                        text,
                        at,
                        size_px,
                        font,
                    } => text_outline(
                        vec![layer_span(text, *size_px, font)],
                        (Frame::Point { origin: *at }, Alignment::Start, None),
                        LineHeight::Multiple(1.25),
                        &format!("{p}/text"),
                        &mut self.b,
                    ),
                };
                self.b.add(
                    &format!("{p}/extrude"),
                    NodeKind::SceneExtrude(SceneExtrude::clone(solid)),
                    &[("geometry", path), ("transform", local)],
                    Vec::new(),
                )
            }
            CompKind::Document(_) | CompKind::Null | CompKind::CompRef(_) => return Ok(None),
        };
        // One node for the comp: every use derives the same id.
        let c = match self.frame {
            Some(c) => c,
            None => {
                let c = self.b.add("canvas_frame", turn(), &[], Vec::new());
                self.frame = Some(c);
                c
            }
        };
        let scene = self.b.add(
            &format!("{p}/scene"),
            NodeKind::SceneTransform(SceneTransform {}),
            &[("scene", made), ("transform", c)],
            Vec::new(),
        );
        Ok(Some(self.shadowed(i, scene)))
    }

    /// The layer's own picture, before it is placed (`None` for a Null).
    fn source(
        &mut self,
        i: usize,
        library: &CompLibrary,
        stack: &mut Vec<String>,
    ) -> Result<Option<Uid>, PixlError> {
        let layer = &self.comp.layers[i];
        let p = self.path(i);
        Ok(match &layer.kind {
            CompKind::Null
            | CompKind::Light(_)
            | CompKind::Mesh(_)
            | CompKind::Extrude { .. } => None,
            CompKind::CompRef(name) => {
                let nested = library.get(name).ok_or_else(|| {
                    PixlError::invalid(
                        &format!("layers[{i}].kind"),
                        format!("no comp named {name:?} in the library"),
                    )
                })?;
                if stack.contains(name) {
                    return Err(PixlError::invalid(
                        &format!("layers[{i}].kind"),
                        format!("comps nest in a cycle: {} -> {name}", stack.join(" -> ")),
                    ));
                }
                stack.push(name.clone());
                let inner = lower(
                    nested,
                    library,
                    Uid::derive(self.b.uid(&p), name),
                    self.options,
                    stack,
                )?;
                stack.pop();
                Some(self.b.add(
                    &format!("{p}/comp"),
                    NodeKind::Subgraph(Subgraph {
                        graph: Box::new(inner),
                        output: "image".to_string(),
                    }),
                    &[],
                    Vec::new(),
                ))
            }
            CompKind::Document(dl) => match &dl.kind {
                DocumentLayerKind::Erase { .. } | DocumentLayerKind::Adjustment { .. } => {
                    return Err(PixlError::invalid(
                        &format!("layers[{i}].kind"),
                        "an erase or adjustment layer rewrites a backdrop; put it in a document, or grade the comp's layers",
                    ));
                }
                DocumentLayerKind::Image { .. }
                | DocumentLayerKind::SmartImage { .. }
                | DocumentLayerKind::Solid { .. }
                | DocumentLayerKind::Gradient { .. }
                | DocumentLayerKind::Vector { .. }
                | DocumentLayerKind::VectorStack { .. }
                | DocumentLayerKind::Text { .. }
                | DocumentLayerKind::TextOnPath { .. }
                | DocumentLayerKind::Paint { .. }
                | DocumentLayerKind::Smudge { .. }
                | DocumentLayerKind::Mixer { .. }
                | DocumentLayerKind::PatternPaint { .. }
                | DocumentLayerKind::Group { .. } => Some(layer_content_to_nodes(
                    dl,
                    (self.comp.width, self.comp.height),
                    None,
                    &format!("{p}/content"),
                    None,
                    &mut self.b,
                )?),
            },
        })
    }

    /// The matte plane of layer `i` (its `matte`), if it has one.
    fn matte(
        &mut self,
        i: usize,
        camera: Option<Uid>,
        library: &CompLibrary,
        stack: &mut Vec<String>,
    ) -> Result<Option<Uid>, PixlError> {
        let Some(m) = &self.comp.layers[i].matte else {
            return Ok(None);
        };
        let j = self.index[m.source.as_str()];
        let p = format!("{}/matte", self.path(i));
        // A Null matte source is an all-zero plane.
        let picture = match self.place(j, camera, library, stack)? {
            Some(u) => u,
            None => self.b.add(
                &format!("{p}/empty"),
                NodeKind::Solid(Solid {
                    rect: Rect::new(0, 0, self.comp.width, self.comp.height),
                    rgb: [0.0; 3],
                    alpha: 0.0,
                    colour: DISPLAY,
                }),
                &[],
                Vec::new(),
            ),
        };
        let (luma, inverted) = match m.mode {
            MatteMode::Alpha => (false, false),
            MatteMode::AlphaInverted => (false, true),
            MatteMode::Luma => (true, false),
            MatteMode::LumaInverted => (true, true),
        };
        let kind = if luma {
            NodeKind::LumaToPlane(LumaToPlane {})
        } else {
            NodeKind::AlphaToPlane(AlphaToPlane {})
        };
        let mut plane = self.b.add(
            &format!("{p}/plane"),
            kind,
            &[("image", picture)],
            Vec::new(),
        );
        if inverted {
            plane = self.b.add(
                &format!("{p}/invert"),
                NodeKind::PlaneInvert(PlaneInvert {}),
                &[("plane", plane)],
                Vec::new(),
            );
        }
        Ok(Some(plane))
    }

    /// Composite layer `i`'s placed picture over `under`.
    fn paint(
        &mut self,
        i: usize,
        under: Uid,
        placed: Uid,
        camera: Option<Uid>,
        library: &CompLibrary,
        stack: &mut Vec<String>,
    ) -> Result<Uid, PixlError> {
        let p = self.path(i);
        let opacity = self.pose(i)?[0];
        let (blend, mask) = self.coverage(i, under, camera, library, stack)?;
        let mut inputs = vec![("under", under), ("over", placed)];
        inputs.extend(mask.map(|m| ("mask", m)));
        Ok(self.b.add(
            &format!("{p}/composite"),
            NodeKind::Composite(Composite {
                blend,
                opacity: 1.0,
            }),
            &inputs,
            vec![leaf("/opacity", Curve::Driven(opacity))],
        ))
    }

    /// Layer `i`'s blend, and its matte and mask as one plane; the mask reads
    /// `under`.
    fn coverage(
        &mut self,
        i: usize,
        under: Uid,
        camera: Option<Uid>,
        library: &CompLibrary,
        stack: &mut Vec<String>,
    ) -> Result<(Blend, Option<Uid>), PixlError> {
        let p = self.path(i);
        let (blend, own_mask) = match &self.comp.layers[i].kind {
            CompKind::Document(dl) => (dl.blend.clone(), dl.mask.as_ref()),
            CompKind::Null
            | CompKind::CompRef(_)
            | CompKind::Light(_)
            | CompKind::Mesh(_)
            | CompKind::Extrude { .. } => (Blend::NORMAL, None),
        };
        let mut mask = self.matte(i, camera, library, stack)?;
        if let Some(own) = own_mask {
            // Its frame is the canvas, whatever hangs over it. One that reads
            // the picture has the backdrop as the layer found it, cut to that.
            let frame = match own.keys_pixels() {
                true => self.b.add(
                    &format!("{p}/mask/frame"),
                    NodeKind::Crop(Crop {
                        rect: Rect::new(0, 0, self.comp.width, self.comp.height),
                    }),
                    &[("image", under)],
                    Vec::new(),
                ),
                false => self.b.uid("canvas"),
            };
            let ns = Uid::derive(self.b.uid(&p), "mask");
            let plane = super::masks::mask_to_nodes(own, ns, frame, self.b.nodes_mut())?;
            mask = Some(match mask {
                Some(m) => self.b.add(
                    &format!("{p}/mask/matte"),
                    NodeKind::PlaneCombine(PlaneCombine {
                        mode: MaskMode::Intersect,
                    }),
                    &[("base", plane), ("layer", m)],
                    Vec::new(),
                ),
                None => plane,
            });
        }
        Ok((blend, mask))
    }
}
