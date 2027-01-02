//! Lottie export: a [`Comp`] written as a Lottie (Bodymovin) JSON document,
//! version 5.7.4 — the investable subset stated below, and nothing else.
//!
//! Source logic, cited: storytold/effectcraft's `crates/lottie`
//! (`export.rs`: a comp becomes the top-level object with `fr`/`ip`/`op`/`w`/
//! `h`/`nm`, layers carry `ind` (1-based position), `parent` (the parent's
//! position), track-matte codes and hidden matte layers, precomps become
//! `assets` entries keyed `comp_<id>` converted recursively, still images
//! become embedded base64 `assets` keyed `image_<id>`, and unsupported
//! sources become hidden nulls so parenting indices survive; `anim.rs`:
//! animated properties become `{a: 1, k: [{t, s, i, o}…]}` with temporal
//! Bézier tangents normalised to the segment (the `Tangents::from_speed`
//! conversion — outgoing point `(dt/segment, dv/Δv)`, incoming point
//! `(1 + dt/segment, 1 + dv/Δv)`, as effectcraft's own fixtures write them),
//! static properties `{a: 0, k}`; `shapes.rs`: a `gr` group is
//! `[sh…, st, fl, tr]` with an identity group transform, stroke
//! `lc`/`lj` are 1-based (butt/miter = 1), dash entries alternate
//! `d`/`g` with an optional `o`; `text.rs`: a text layer's `t` carries
//! document keys `{s: {t, f, s, fc…}, t}` and text on a path is not
//! exported). The Lottie 5.7 body shape itself (`v`, `fr`, `ip`, `op`,
//! `w`, `h`, `nm`, `layers`, `assets`; layer `ty` 0 precomp / 1 solid /
//! 2 image / 3 null / 4 shape / 5 text; shape items `gr`/`sh`/`fl`/`st`/
//! `tr`; keyframe tangents above) is the public Bodymovin format.
//!
//! PIXL adaptations, stated rather than inherited:
//!
//! - **Colours are converted, never copied.** Document colours are linear
//!   PixlRGB; Lottie colours are sRGB `0..=1`. Every colour goes through
//!   the crate's analytic working-space → sRGB move
//!   (`cms::SpaceMove::into_named(Srgb)`, the inverse of the move
//!   `svg_import` uses) and is clamped into `0..=1` (an out-of-gamut
//!   linear colour clamps, stated). Solid layers carry it as `#rrggbb`.
//! - **Animation follows `render_comp`'s semantics.** An
//!   `AnimLayer` `Param::Animated` track becomes Lottie keyframes; a
//!   `Param::Constant` leaves the wrapped layer's value (as in
//!   `comp`'s bake — the override is the animation). Null/CompRef base
//!   pose is identity. Bézier tangents come from
//!   `crate::anim::BezierCurve::from_track` applied per dimension to the
//!   track converted into Lottie units, then normalised per segment as
//!   above. Key times round to the nearest frame
//!   ([`Time::frame_index`]); when two keys land on one frame the later
//!   key wins (stated). A track that collapses to one key is a static
//!   property.
//! - **The pose mapping is the document transform's, restated in Lottie
//!   terms.** Document: `doc(p) = R(p·scale − anchor) + anchor + offset`.
//!   Lottie composes about its anchor point `a` as `p + R·S·(q − a)`, so
//!   `ks.p = anchor + offset` (the anchor
//!   lands there whatever rotation/scale do) and `ks.a = anchor / scale`
//!   per axis (the document scales before it takes the anchor; keyed per
//!   frame where the scale moves), `ks.s = scale × 100`,
//!   `ks.r = rotation_degrees` (both conventions are clockwise-positive
//!   in y-down screen space, so the number copies), `ks.o = opacity × 100`.
//!   An animated offset therefore keys `p` at `anchor + key`, per axis.
//! - **Expressions are baked at the first frame, per targeted property**,
//!   with the same evaluation `comp` states (vars `time`, `index`,
//!   `opacity`, `audio` = 0 — this request carries no audio — and
//!   `layer:<name>.opacity` over already-evaluated layers), and a note
//!   per layer. They are not written as Lottie `x` strings.
//! - **`transform4`** layers are decomposed to offset/scale/rotation with
//!   anchor 0 (as `comp` decomposes a world), animated pose tracks over
//!   them are not exported, and a sheared/perspective `transform4` is
//!   refused by `layers[i].transform4`.
//!
//! ## The stated subset (anything else is in `skipped`, never silent)
//!
//! | PIXL | Lottie |
//! |---|---|
//! | `Comp` | top-level `{v: "5.7.4", fr, ip, op, w, h, nm, assets, layers}`; `ip`/`op` are the request's `start`/`end` at `fps`; `op ≤ ip` is refused by `end` |
//! | Document `Solid` | `ty: 1`, `#rrggbb` colour, `sw`/`sh` = containing comp size |
//! | Document `Image` | `ty: 2` + embedded asset: the source's bytes base64 as a data URI (`image/png`, `image/tiff` or `image/jxl` by variant — only PNG renders in most players, noted otherwise), `w`/`h` from decoding the raster |
//! | Document `Vector` | `ty: 4`, one `gr`: one `sh` per exported subpath (`v` anchors, `i` = in_ctrl − anchor, `o` = out_ctrl − anchor, `c` closed; y-down in both), then `st`, `fl`, then identity `tr`; `FillRule` → `fr` (1 nonzero, 2 evenodd) |
//! | Document `VectorStack` | `ty: 4`, one `gr` per fill then per stroke, in stated paint order, the path repeated in each |
//! | Document `Text` | `ty: 5`, `t.d.k[0].s = {t, f: "", s: size_px, lh: 1.25 × size, fc, j}`, lines broken by `\r`; `at` (and a baseline 0.8 × size below it, the export holding no font) is folded into `ks.a` (the stated minimal subset: font name is empty so players substitute; frames/wrapping are noted, not exported) |
//! | `CompKind::Null` | `ty: 3` |
//! | `CompKind::CompRef` | `ty: 0` + a precomp asset (`comp_<sanitised name>`, counter-suffixed on collision, encounter order) converted recursively; depth past 16 and comp cycles are refused by `graph` with the chain spelled out |
//! | parent | `parent` = the parent layer's `ind` (1 + its place in the comp) |
//! | stacking | `layers` is the comp's reversed (Lottie's first is on top), a matte source of one layer directly above it; in a `gr` the stroke stands before the fill, and a `VectorStack`'s groups topmost first |
//! | matte | `tt` on the matted layer (1 alpha, 2 alpha inverted, 3 luma, 4 luma inverted), `tp` = the source's `ind`, and `td: 1` on the matte source layer |
//! | disabled (`enabled: false` on either layer) | `hd: 1` |
//! | blend | `bm` for the modes Lottie names (0 normal … 15 luminosity); an unmappable mode is noted and `bm: 0` is written |
//!
//! Skipped, each with a note in [`LottieExportReport::skipped`] and the
//! layer emitted as a hidden null (`ty: 3`, `hd: 1`) so `ind`/parent
//! links survive — exactly effectcraft's unsupported-source treatment:
//! Document `SmartImage` (its filters have no Lottie form), `Gradient`,
//! `Paint`, `TextOnPath`, `Group` (its children are not exported),
//! `Adjustment`. Also noted per layer when present: gradient/pattern
//! paints (no `fl`/`st` item for that paint), stroke alignment other
//! than centre and variable width profiles, dash-offset entries only
//! with dashes, inverted vector fills, `Subtract`/`Intersect`/`Exclude`
//! subpath operations (that subpath is skipped), masks, layer styles,
//! liquify, warp grids, motion-blur shutters, camera `depth`, and
//! non-PNG image assets. Every layer's visibility window is the whole
//! comp range (`ip`/`op` at the request's frames, `st` 0) — a
//! `CompLayer` states no window of its own.
//!
//! Numbers are rounded to four decimals. Asset ids are deterministic:
//! `image_0…` in encounter order, `comp_<name>` for precomps. There is
//! no `threads` field: the export does no pixel work (image rasters are
//! read only for their bytes and size). Caps: the comp dimensions are
//! held to `limits` (`TooLarge` by `comp`, as a document is), and the
//! whole export is refused past 100 000 emitted layers or 1 000 000
//! emitted keyframes, by `comp.layers` / `animation`.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde_json::{Map, Value, json};

use crate::anim::BezierCurve;
use crate::cancel::{Cancel, CancelToken};
use crate::color::cms::SpaceMove;
use crate::color::grade::BlendMode;
use crate::color::mask::RasterRef;
use crate::color::mask_run;
use crate::color::{ColourSpaceRef, RenderingIntent};
use crate::comp::{Comp, CompKind, CompLayer, CompLibrary, MAX_COMP_DEPTH, MatteMode, ParamTarget};
use crate::document::{
    DocumentLayer, DocumentLayerKind, FillRule as DocFillRule, LineCap, LineJoin, PathOp,
    StrokeAlign, Subpath, VectorPaint, VectorPath, VectorStroke,
};
use crate::error::PixlError;
use crate::limits::{Cap, Limits};
use crate::time::Rational;
use crate::video::{FrameRate, Keyframe, Param, Time, Track};

/// Past this many emitted layers the export is a program, not a picture.
const MAX_LAYERS: usize = 100_000;
/// Past this many emitted keyframes the export is refused likewise.
const MAX_KEYFRAMES: usize = 1_000_000;
/// A text's baseline below the top of its em box, in sizes. The export holds
/// no font, so it states the usual ascent.
const TEXT_ASCENT: f64 = 0.8;
/// The document's line pitch, in sizes.
const LINE_HEIGHT: f64 = 1.25;

/// What one [`export_lottie`] call needs. No `threads`: the export does
/// no pixel work (see the module docs).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LottieExportRequest {
    /// The composition to export: its own layers become the top-level
    /// `layers`.
    pub comp: Comp,
    /// The registry a `CompRef` resolves against (the root comp itself
    /// also resolves, as in `render_comp`).
    pub library: CompLibrary,
    /// The first exported frame (`ip`), at `fps`.
    pub start: Time,
    /// The last exported frame (`op`); its frame must exceed `start`'s.
    pub end: Time,
    /// The frame rate every time is converted at (`fr`, and frame
    /// numbers for keys and layer windows).
    pub fps: FrameRate,
    /// The largest comp this call may export, checked before a layer is
    /// built (`TooLarge` by `comp`).
    pub limits: Option<Limits>,
    /// Looked at between layers.
    #[serde(skip)]
    pub cancel: Option<Arc<CancelToken>>,
}

/// What one export made: the JSON text, and honestly, what it did not take.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LottieExportReport {
    /// The Lottie document, pretty-printed (for diffability), numbers
    /// rounded to four decimals.
    pub json: String,
    /// Every layer, paint or feature not exported, with its reason, in
    /// encounter order. Empty when the comp was wholly inside the
    /// stated subset.
    pub skipped: Vec<String>,
    /// What was emitted: total layers (root and precomps, hidden-null
    /// placeholders included), total animated keyframes, and precomp
    /// assets.
    pub stats: LottieStats,
    /// The size, frame range and counts, in words.
    pub line: String,
}

/// The counts of a [`LottieExportReport`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, serde::Serialize, serde::Deserialize)]
#[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
#[serde(deny_unknown_fields)]
pub struct LottieStats {
    /// Layers written.
    pub layers: usize,
    /// Keyframes written.
    pub keyframes: usize,
    /// Compositions written.
    pub comps: usize,
}

/// Export `request.comp` as a Lottie 5.7.4 JSON document (see the module
/// docs for the exact subset). Refusals name the field to change: `fps`,
/// `start`/`end`, `limits`, `comp`/`comp.layers`, `graph` (a parent,
/// matte or comp cycle, or nesting past 16), or a layer's own field.
pub fn export_lottie(request: LottieExportRequest) -> Result<LottieExportReport, PixlError> {
    let LottieExportRequest {
        comp,
        library,
        start,
        end,
        fps,
        limits,
        cancel,
    } = request;
    if fps.fps.den <= 0 || fps.fps.num <= 0 {
        return Err(PixlError::invalid(
            "fps",
            format!(
                "must be a positive frame rate, got {}/{} — state fps > 0",
                fps.fps.num, fps.fps.den
            ),
        ));
    }
    if start.timescale == 0 {
        return Err(PixlError::invalid(
            "start",
            format!(
                "timescale must be greater than 0, got 0 (ticks {})",
                start.ticks
            ),
        ));
    }
    if end.timescale == 0 {
        return Err(PixlError::invalid(
            "end",
            format!(
                "timescale must be greater than 0, got 0 (ticks {})",
                end.ticks
            ),
        ));
    }
    if let Some(l) = &limits {
        l.validate("limits")?;
    }
    let ip = start.frame_index(fps);
    let op = end.frame_index(fps);
    if op <= ip {
        return Err(PixlError::invalid(
            "end",
            format!(
                "end is frame {op} at this fps and start is frame {ip}: op must exceed ip — state an end after start"
            ),
        ));
    }
    let cancel = Cancel::of(cancel.as_ref());
    cancel.check("lottie")?;

    let move_ = SpaceMove::into_named(
        &ColourSpaceRef::Srgb,
        3,
        RenderingIntent::RelativeColorimetric,
        false,
    )?;
    let mut ex = Exporter {
        fps,
        fps_f64: fps.fps.to_f64(),
        ip,
        op,
        start,
        library: &library,
        root: &comp,
        limits: &limits,
        cancel,
        move_,
        skipped: Vec::new(),
        assets: Vec::new(),
        asset_ids: HashMap::new(),
        used_ids: HashSet::new(),
        images: HashMap::new(),
        image_counter: 0,
        layers_total: 0,
        keyframes_total: 0,
        comps_total: 0,
    };
    ex.validate_graph(&comp)?;
    let mut stack = vec![comp.name.clone()];
    let layers = ex.convert_layers(&comp, 0, &mut stack)?;
    cancel.check("lottie")?;

    let fr = r4(ex.fps_f64);
    let mut root = Map::new();
    root.insert("v".into(), json!("5.7.4"));
    root.insert("fr".into(), num(fr));
    root.insert("ip".into(), json!(ip));
    root.insert("op".into(), json!(op));
    root.insert("w".into(), json!(comp.width));
    root.insert("h".into(), json!(comp.height));
    root.insert("nm".into(), json!(comp.name));
    root.insert("ddd".into(), json!(0));
    root.insert("assets".into(), Value::Array(ex.assets.clone()));
    root.insert("layers".into(), Value::Array(layers));
    let text = serde_json::to_string_pretty(&Value::Object(root))
        .map_err(|e| PixlError::encode("lottie", e.to_string()))?;

    let stats = LottieStats {
        layers: ex.layers_total,
        keyframes: ex.keyframes_total,
        comps: ex.comps_total,
    };
    let line = format!(
        "lottie {:?}: {}x{} frames {}..{} at {} fps, {} layer(s), {} keyframe(s), {} precomp(s), {} skipped",
        comp.name,
        comp.width,
        comp.height,
        ip,
        op,
        r4(ex.fps_f64),
        stats.layers,
        stats.keyframes,
        stats.comps,
        ex.skipped.len(),
    );
    Ok(LottieExportReport {
        json: text,
        skipped: ex.skipped.clone(),
        stats,
        line,
    })
}

// ── Numbers ────────────────────────────────────────────────────────────────

fn r4(v: f64) -> f64 {
    let r = (v * 10_000.0).round() / 10_000.0;
    if r == 0.0 { 0.0 } else { r }
}

fn num(v: f64) -> Value {
    serde_json::Number::from_f64(r4(v)).map_or_else(|| json!(0), Value::Number)
}

fn arr(values: &[f64]) -> Value {
    Value::Array(values.iter().map(|&v| num(v)).collect())
}

fn anim_static(values: &[f64]) -> Value {
    json!({"a": 0, "k": arr(values)})
}

fn anim_static_scalar(v: f64) -> Value {
    json!({"a": 0, "k": num(v)})
}

fn invalid(field: &str, detail: impl std::fmt::Display) -> PixlError {
    PixlError::invalid(field, detail)
}

fn remap_field(e: PixlError, field: &str) -> PixlError {
    match e {
        PixlError::InvalidRequest { detail, .. } => invalid(field, detail),
        other => other,
    }
}

// ── Exporter ───────────────────────────────────────────────────────────────

/// A layer's evaluated pose (see `comp`'s `Values`).
#[derive(Debug, Clone, Copy)]
struct Values {
    opacity: f32,
    offset: [f32; 2],
    scale: [f32; 2],
    rotation: f32,
    anchor: [f32; 2],
}

struct Exporter<'a> {
    fps: FrameRate,
    fps_f64: f64,
    ip: i64,
    op: i64,
    start: Time,
    library: &'a CompLibrary,
    root: &'a Comp,
    limits: &'a Option<Limits>,
    cancel: Cancel<'a>,
    move_: SpaceMove,
    skipped: Vec<String>,
    assets: Vec<Value>,
    /// Comp name → allocated precomp asset id.
    asset_ids: HashMap<String, String>,
    used_ids: HashSet<String>,
    /// Raster dedup key → asset id.
    images: HashMap<String, String>,
    image_counter: usize,
    layers_total: usize,
    keyframes_total: usize,
    comps_total: usize,
}

impl<'a> Exporter<'a> {
    fn resolve(&self, name: &str) -> Option<&'a Comp> {
        let library = self.library;
        let root = self.root;
        library
            .get(name)
            .or_else(|| (name == root.name).then_some(root))
    }

    fn note(&mut self, s: String) {
        if !self.skipped.contains(&s) {
            self.skipped.push(s);
        }
    }

    /// Linear PixlRGB → sRGB `0..=1`, clamped; refused by `field` when a
    /// component is not finite.
    fn srgb(&self, colour: [f32; 3], field: &str) -> Result<[f64; 3], PixlError> {
        for (i, c) in colour.iter().enumerate() {
            if !c.is_finite() {
                return Err(invalid(
                    field,
                    format!("colour[{i}] must be finite, got {c}"),
                ));
            }
        }
        let mut buf = vec![colour[0], colour[1], colour[2]];
        self.move_.apply(&mut buf, 1)?;
        Ok([
            f64::from(buf[0]).clamp(0.0, 1.0),
            f64::from(buf[1]).clamp(0.0, 1.0),
            f64::from(buf[2]).clamp(0.0, 1.0),
        ])
    }

    fn srgb_arr(&self, colour: [f32; 3], field: &str) -> Result<Value, PixlError> {
        Ok(arr(&self.srgb(colour, field)?))
    }

    // ── Graph validation: comp's own contract (`comp::validate_graph`, the
    // nesting depth with it), plus what this export states on top: the size
    // limit. ─────────────────────────────────────────────────────────────

    fn validate_graph(&self, root: &'a Comp) -> Result<(), PixlError> {
        crate::comp::validate_graph(root, self.library)?;
        self.check_extent(root, &mut HashSet::new())
    }

    /// The limit on the canvas of `comp` and of every comp under it, each
    /// once (acyclic and shallow: `validate_graph` has seen to both).
    fn check_extent(&self, comp: &'a Comp, seen: &mut HashSet<&'a str>) -> Result<(), PixlError> {
        self.cancel.check("lottie")?;
        Cap::new(self.limits.as_ref(), "comp")
            .check(u64::from(comp.width), u64::from(comp.height))?;
        for l in &comp.layers {
            let CompKind::CompRef(target) = &l.kind else {
                continue;
            };
            if seen.insert(target)
                && let Some(tc) = self.resolve(target)
            {
                self.check_extent(tc, seen)?;
            }
        }
        Ok(())
    }

    // ── Evaluation at the first frame (for expressions) ─────────────────

    /// Every layer's pose at `start`: base, animated sample, then
    /// expressions in topological order — `comp`'s bake at one time,
    /// minus audio (0) and camera (none here). Returns the poses and,
    /// per layer, the properties an expression drives.
    fn evaluate_at_start(
        &self,
        comp: &Comp,
        topo: &[usize],
    ) -> Result<(Vec<Values>, Vec<Vec<ParamTarget>>), PixlError> {
        let mut values: Vec<Values> = Vec::with_capacity(comp.layers.len());
        for (i, l) in comp.layers.iter().enumerate() {
            values.push(base_values(l, i)?);
        }
        let mut targeted: Vec<Vec<ParamTarget>> = comp.layers.iter().map(|_| Vec::new()).collect();
        let mut opacity_of: HashMap<String, f64> = HashMap::new();
        for &i in topo {
            let layer = &comp.layers[i];
            let a = &layer.animation;
            if let Some(Param::Animated(tr)) = &a.opacity {
                values[i].opacity = tr.sample(self.start).ok_or_else(|| {
                    invalid(
                        &format!("layers[{i}].animation.opacity"),
                        "an animated track needs at least one key",
                    )
                })?;
            }
            if let Some(Param::Animated(tr)) = &a.offset {
                values[i].offset = tr.sample(self.start).ok_or_else(|| {
                    invalid(
                        &format!("layers[{i}].animation.offset"),
                        "an animated track needs at least one key",
                    )
                })?;
            }
            if let Some(Param::Animated(tr)) = &a.scale {
                values[i].scale = tr.sample(self.start).ok_or_else(|| {
                    invalid(
                        &format!("layers[{i}].animation.scale"),
                        "an animated track needs at least one key",
                    )
                })?;
            }
            if let Some(Param::Animated(tr)) = &a.rotation_degrees {
                values[i].rotation = tr.sample(self.start).ok_or_else(|| {
                    invalid(
                        &format!("layers[{i}].animation.rotation_degrees"),
                        "an animated track needs at least one key",
                    )
                })?;
            }
            for (bi, b) in layer.expressions.iter().enumerate() {
                let mut vars: HashMap<String, f64> = HashMap::new();
                vars.insert("time".into(), self.start.to_f64());
                vars.insert("index".into(), i as f64);
                vars.insert("opacity".into(), f64::from(values[i].opacity));
                vars.insert("audio".into(), 0.0);
                vars.insert(
                    format!("layer:{}.opacity", layer.name),
                    f64::from(values[i].opacity),
                );
                for (name, op) in &opacity_of {
                    vars.insert(format!("layer:{name}.opacity"), *op);
                }
                let mut ctx = crate::expr::ExprCtx {
                    time_secs: self.start.to_f64(),
                    vars,
                    seed: i as u32,
                    cycle: None,
                };
                let field = format!("layers[{i}].expressions[{bi}].expr");
                let val = crate::expr::eval(&b.expr, &ctx).map_err(|e| remap_field(e, &field))?;
                ctx.vars.clear();
                if !val.is_finite() {
                    return Err(invalid(
                        &field,
                        format!("evaluated to {val}; every value must be a number"),
                    ));
                }
                if !targeted[i].contains(&b.target) {
                    targeted[i].push(b.target);
                }
                match b.target {
                    ParamTarget::Opacity => values[i].opacity = val.clamp(0.0, 1.0) as f32,
                    ParamTarget::OffsetX => values[i].offset[0] = val as f32,
                    ParamTarget::OffsetY => values[i].offset[1] = val as f32,
                    ParamTarget::ScaleX => {
                        if val == 0.0 {
                            return Err(invalid(
                                &field,
                                "a scale expression evaluated to 0 — state a non-zero scale",
                            ));
                        }
                        values[i].scale[0] = val as f32;
                    }
                    ParamTarget::ScaleY => {
                        if val == 0.0 {
                            return Err(invalid(
                                &field,
                                "a scale expression evaluated to 0 — state a non-zero scale",
                            ));
                        }
                        values[i].scale[1] = val as f32;
                    }
                    ParamTarget::Rotation => values[i].rotation = val as f32,
                }
            }
            opacity_of.insert(layer.name.clone(), f64::from(values[i].opacity));
            // A stated transform4 replaces the pose in comp's bake;
            // restate that here so expression-baked statics match it.
            if layer.transform4.is_some() {
                let b = base_values(layer, i)?;
                values[i].offset = b.offset;
                values[i].scale = b.scale;
                values[i].rotation = b.rotation;
                values[i].anchor = b.anchor;
                targeted[i].clear();
            }
        }
        Ok((values, targeted))
    }

    // ── Layer conversion ────────────────────────────────────────────────

    fn convert_layers(
        &mut self,
        comp: &Comp,
        depth: usize,
        stack: &mut Vec<String>,
    ) -> Result<Vec<Value>, PixlError> {
        self.cancel.check("lottie")?;
        let topo = crate::comp::topo_order(comp)?;
        let (eff, targeted) = self.evaluate_at_start(comp, &topo)?;
        let ind_of: HashMap<&str, i64> = comp
            .layers
            .iter()
            .enumerate()
            .map(|(i, l)| (l.name.as_str(), i as i64 + 1))
            .collect();
        // How many layers each matte source serves.
        let mut matte_sources: HashMap<&str, usize> = HashMap::new();
        for m in comp.layers.iter().filter_map(|l| l.matte.as_ref()) {
            *matte_sources.entry(m.source.as_str()).or_default() += 1;
        }
        let mut out = Vec::with_capacity(comp.layers.len());
        for (i, layer) in comp.layers.iter().enumerate() {
            self.cancel.check("lottie")?;
            self.layers_total += 1;
            if self.layers_total > MAX_LAYERS {
                return Err(invalid(
                    "comp.layers",
                    format!("past {MAX_LAYERS} emitted layers — split the comp graph"),
                ));
            }
            out.push(self.convert_layer(
                comp,
                i,
                layer,
                &ind_of,
                &matte_sources,
                &eff[i],
                &targeted[i],
                depth,
                stack,
            )?);
        }
        // Lottie lists the topmost first and a comp paints `layers[0]`
        // first. A matte source of one layer stands directly above it, for
        // players that ignore `tp` (it paints nothing wherever it stands).
        let lone = |i: usize| matte_sources.get(comp.layers[i].name.as_str()) == Some(&1);
        let mut out: Vec<Option<Value>> = out.into_iter().map(Some).collect();
        let mut listed = Vec::with_capacity(out.len());
        for top in (0..comp.layers.len()).rev().filter(|&i| !lone(i)) {
            let mut run = vec![top];
            let mut at = top;
            while let Some(m) = &comp.layers[at].matte {
                let Some(&ind) = ind_of.get(m.source.as_str()) else {
                    break;
                };
                at = ind as usize - 1;
                if !lone(at) {
                    break;
                }
                run.push(at);
            }
            listed.extend(run.iter().rev().filter_map(|&i| out[i].take()));
        }
        Ok(listed)
    }

    #[expect(clippy::too_many_arguments)]
    fn convert_layer(
        &mut self,
        comp: &Comp,
        idx: usize,
        layer: &CompLayer,
        ind_of: &HashMap<&str, i64>,
        matte_sources: &HashMap<&str, usize>,
        eff: &Values,
        targeted: &[ParamTarget],
        depth: usize,
        stack: &mut Vec<String>,
    ) -> Result<Value, PixlError> {
        let field = format!("layers[{idx}]");
        let anchor = eff.anchor;
        if !layer.expressions.is_empty() {
            self.note(format!(
                "expressions baked at first frame: {} (sampled at frame {} and written static; expressions are not exported)",
                layer.name, self.ip
            ));
        }
        if layer.transform4.is_some() {
            self.note(format!(
                "{}: transform4 decomposed to offset/scale/rotation (anchor 0); animated pose tracks over it are not exported",
                layer.name
            ));
        }
        if let Some(sh) = layer.motion_blur
            && sh.samples > 1
        {
            self.note(format!(
                "{}: motion-blur shutter ({} samples) is not exported",
                layer.name, sh.samples
            ));
        }
        if layer.depth.is_some() {
            self.note(format!(
                "{}: camera depth (parallax) is not exported",
                layer.name
            ));
        }

        if layer.space.is_some() {
            return Err(PixlError::invalid(
                &format!("{field}.space"),
                "Lottie states no depth, tilt, material or shadow here — leave space unstated in the comp exported",
            ));
        }

        let has_t4 = layer.transform4.is_some();
        let anim = &layer.animation;
        // Per-property sources (module docs). A Constant leaves the
        // wrapped value; an Animated track keys unless an expression
        // bakes that property/dimension at the first frame.
        let has_target = |t: ParamTarget| targeted.contains(&t);
        let opacity_src = if has_target(ParamTarget::Opacity) || has_t4 {
            DimSrc::Static(vec![f64::from(eff.opacity) * 100.0])
        } else {
            match &anim.opacity {
                Some(Param::Animated(tr)) => {
                    DimSrc::Animated(vec![scalar_track(tr, |v| f64::from(v) * 100.0)])
                }
                _ => DimSrc::Static(vec![f64::from(eff.opacity) * 100.0]),
            }
        };
        let mut pos_dims: Vec<DimSrc> = Vec::with_capacity(2);
        let mut scale_dims: Vec<DimSrc> = Vec::with_capacity(2);
        for (d, off_target, scale_target) in [
            (0usize, ParamTarget::OffsetX, ParamTarget::ScaleX),
            (1usize, ParamTarget::OffsetY, ParamTarget::ScaleY),
        ] {
            pos_dims.push(if has_target(off_target) || has_t4 {
                DimSrc::Static(vec![f64::from(anchor[d] + eff.offset[d])])
            } else {
                match &anim.offset {
                    Some(Param::Animated(tr)) => {
                        DimSrc::Animated(vec![vec2_dim_track(tr, d, |v| f64::from(anchor[d] + v))])
                    }
                    _ => DimSrc::Static(vec![f64::from(anchor[d] + eff.offset[d])]),
                }
            });
            scale_dims.push(if has_target(scale_target) || has_t4 {
                DimSrc::Static(vec![f64::from(eff.scale[d]) * 100.0])
            } else {
                match &anim.scale {
                    Some(Param::Animated(tr)) => {
                        DimSrc::Animated(vec![vec2_dim_track(tr, d, |v| f64::from(v) * 100.0)])
                    }
                    _ => DimSrc::Static(vec![f64::from(eff.scale[d]) * 100.0]),
                }
            });
        }
        let rotation_src = if has_target(ParamTarget::Rotation) || has_t4 {
            DimSrc::Static(vec![f64::from(eff.rotation)])
        } else {
            match &anim.rotation_degrees {
                Some(Param::Animated(tr)) => DimSrc::Animated(vec![scalar_track(tr, f64::from)]),
                _ => DimSrc::Static(vec![f64::from(eff.rotation)]),
            }
        };

        let ks_opacity = self.build_prop(&opacity_src, &format!("{field}.animation.opacity"))?;
        let ks_pos = self.build_prop2(&pos_dims, &format!("{field}.animation.offset"))?;
        let ks_scale = self.build_prop2(&scale_dims, &format!("{field}.animation.scale"))?;
        let ks_rot = self.build_prop(
            &rotation_src,
            &format!("{field}.animation.rotation_degrees"),
        )?;
        let mut ks = Map::new();
        ks.insert("o".into(), ks_opacity);
        ks.insert("r".into(), ks_rot);
        ks.insert("p".into(), ks_pos);
        ks.insert("s".into(), ks_scale);
        let scale_track = match &anim.scale {
            Some(Param::Animated(tr)) => Some(tr),
            _ => None,
        };
        let ks_anchor = self.anchor_prop(
            anchor.map(f64::from),
            text_origin(&layer.kind),
            &scale_dims,
            scale_track,
            &format!("{field}.animation.scale"),
        )?;
        ks.insert("a".into(), ks_anchor);

        let mut obj = Map::new();
        obj.insert("nm".into(), json!(layer.name));
        obj.insert("ind".into(), json!(idx as i64 + 1));
        obj.insert("ip".into(), json!(self.ip));
        obj.insert("op".into(), json!(self.op));
        // A layer's own clock is the comp's: keys and windows are written
        // in absolute frames, and a nested comp runs at the same time.
        obj.insert("st".into(), json!(0));
        obj.insert("ks".into(), Value::Object(ks));
        if let Some(p) = &layer.parent
            && let Some(&pind) = ind_of.get(p.as_str())
        {
            obj.insert("parent".into(), json!(pind));
        }
        let mut disabled = !layer.enabled;
        if let CompKind::Document(dl) = &layer.kind
            && !dl.enabled
        {
            disabled = true;
        }
        if disabled {
            obj.insert("hd".into(), json!(1));
        }

        match &layer.kind {
            CompKind::Null => {
                obj.insert("ty".into(), json!(3));
            }
            CompKind::CompRef(target) => {
                let id = self.ensure_precomp(target, depth, stack)?;
                let (w, h) = self
                    .resolve(target)
                    .map(|c| (c.width, c.height))
                    .unwrap_or((comp.width, comp.height));
                obj.insert("ty".into(), json!(0));
                obj.insert("refId".into(), json!(id));
                obj.insert("w".into(), json!(w));
                obj.insert("h".into(), json!(h));
            }
            CompKind::Document(dl) => {
                self.convert_document_layer(comp, idx, layer, dl, &mut obj)?;
            }
            CompKind::Light(_) | CompKind::Mesh(_) | CompKind::Extrude { .. } => {
                return Err(PixlError::invalid(
                    &format!("layers[{idx}].kind"),
                    "Lottie has no light, mesh or solid layer — leave it out of the comp exported",
                ));
            }
        }

        if let Some(m) = &layer.matte {
            let tt = match m.mode {
                MatteMode::Alpha => 1,
                MatteMode::AlphaInverted => 2,
                MatteMode::Luma => 3,
                MatteMode::LumaInverted => 4,
            };
            obj.insert("tt".into(), json!(tt));
            if let Some(&sind) = ind_of.get(m.source.as_str()) {
                obj.insert("tp".into(), json!(sind));
            }
        }
        if matte_sources.contains_key(layer.name.as_str()) {
            obj.remove("hd");
            obj.insert("td".into(), json!(1));
        }
        Ok(Value::Object(obj))
    }

    fn convert_document_layer(
        &mut self,
        comp: &Comp,
        idx: usize,
        layer: &CompLayer,
        dl: &DocumentLayer,
        obj: &mut Map<String, Value>,
    ) -> Result<(), PixlError> {
        let field = format!("layers[{idx}]");
        if dl.mask.is_some() {
            self.note(format!("{}: layer mask is not exported", layer.name));
        }
        if !dl.styles.is_empty() {
            self.note(format!(
                "{}: layer styles ({}) are not exported",
                layer.name,
                dl.styles.len()
            ));
        }
        if !dl.liquify.is_empty() {
            self.note(format!("{}: liquify strokes are not exported", layer.name));
        }
        if dl.transform.warp.is_some() {
            self.note(format!("{}: warp grid is not exported", layer.name));
        }
        match blend_to_lottie(dl.blend.mode) {
            Some(bm) => {
                obj.insert("bm".into(), json!(bm));
            }
            None => {
                self.note(format!(
                    "{}: blend mode {:?} has no Lottie equivalent (bm 0 written)",
                    layer.name, dl.blend.mode
                ));
                obj.insert("bm".into(), json!(0));
            }
        }

        let hidden_null = |ex: &mut Exporter<'_>, obj: &mut Map<String, Value>, why: String| {
            ex.note(why);
            obj.insert("ty".into(), json!(3));
            obj.insert("hd".into(), json!(1));
        };

        match &dl.kind {
            DocumentLayerKind::Solid { colour } => {
                let c = self.srgb(*colour, &format!("{field}.kind.colour"))?;
                let hex = format!(
                    "#{:02x}{:02x}{:02x}",
                    (c[0] * 255.0).round() as u32,
                    (c[1] * 255.0).round() as u32,
                    (c[2] * 255.0).round() as u32
                );
                obj.insert("ty".into(), json!(1));
                obj.insert("sc".into(), json!(hex));
                obj.insert("sw".into(), json!(comp.width));
                obj.insert("sh".into(), json!(comp.height));
            }
            DocumentLayerKind::Image { source, .. } => {
                let id = self.image_asset(source, idx, &layer.name)?;
                obj.insert("ty".into(), json!(2));
                obj.insert("refId".into(), json!(id));
            }
            DocumentLayerKind::Vector { path, fill, stroke } => {
                let shapes =
                    vec![self.shape_group(layer, idx, path, fill.as_ref(), stroke.as_ref())?];
                obj.insert("ty".into(), json!(4));
                obj.insert("shapes".into(), Value::Array(shapes));
            }
            DocumentLayerKind::VectorStack {
                path,
                fills,
                strokes,
            } => {
                let mut shapes = Vec::new();
                for fill in fills {
                    shapes.push(self.shape_group(layer, idx, path, Some(fill), None)?);
                }
                for stroke in strokes {
                    shapes.push(self.shape_group(layer, idx, path, None, Some(stroke))?);
                }
                // Painted bottom first here, listed topmost first there.
                shapes.reverse();
                obj.insert("ty".into(), json!(4));
                obj.insert("shapes".into(), Value::Array(shapes));
            }
            DocumentLayerKind::Text {
                text,
                at,
                size_px,
                colour,
                frames,
                ..
            } => {
                let t = self.text_data(layer, idx, text, *at, *size_px, *colour, frames)?;
                obj.insert("ty".into(), json!(5));
                obj.insert("t".into(), t);
            }
            DocumentLayerKind::TextOnPath { .. } => {
                hidden_null(
                    self,
                    obj,
                    format!(
                        "{}: text on a path is not exported (layer emitted as a hidden null)",
                        layer.name
                    ),
                );
            }
            DocumentLayerKind::SmartImage { .. } => {
                hidden_null(
                    self,
                    obj,
                    format!(
                        "{}: SmartImage (image with filters) is not exported — its filters have no Lottie form (layer emitted as a hidden null)",
                        layer.name
                    ),
                );
            }
            DocumentLayerKind::Gradient { .. } => {
                hidden_null(
                    self,
                    obj,
                    format!(
                        "{}: a gradient layer is not exported (layer emitted as a hidden null)",
                        layer.name
                    ),
                );
            }
            DocumentLayerKind::Paint { .. } => {
                hidden_null(
                    self,
                    obj,
                    format!(
                        "{}: a paint (brush strokes) layer is not exported (layer emitted as a hidden null)",
                        layer.name
                    ),
                );
            }
            DocumentLayerKind::Smudge { .. }
            | DocumentLayerKind::Mixer { .. }
            | DocumentLayerKind::Erase { .. }
            | DocumentLayerKind::PatternPaint { .. } => {
                hidden_null(
                    self,
                    obj,
                    format!(
                        "{}: a smudge/mixer/eraser/pattern-paint layer is not exported (layer emitted as a hidden null)",
                        layer.name
                    ),
                );
            }
            DocumentLayerKind::Group { .. } => {
                hidden_null(
                    self,
                    obj,
                    format!(
                        "{}: a document group is not exported and its children are not exported with it (layer emitted as a hidden null)",
                        layer.name
                    ),
                );
            }
            DocumentLayerKind::Adjustment { .. } => {
                hidden_null(
                    self,
                    obj,
                    format!(
                        "{}: adjustment layers are not part of Lottie (layer emitted as a hidden null)",
                        layer.name
                    ),
                );
            }
        }
        Ok(())
    }

    #[expect(clippy::too_many_arguments)]
    fn text_data(
        &mut self,
        layer: &CompLayer,
        idx: usize,
        text: &str,
        at: [f32; 2],
        size_px: f32,
        colour: [f32; 3],
        frames: &[crate::document::TextFrame],
    ) -> Result<Value, PixlError> {
        let field = format!("layers[{idx}].kind");
        if !size_px.is_finite() || !at[0].is_finite() || !at[1].is_finite() {
            return Err(invalid(&field, "text at/size_px must be finite"));
        }
        self.note(format!(
            "{}: text font is exported as f: \"\" so players substitute a font; glyphs are the player's, not the document font's, and the baseline is taken {TEXT_ASCENT} of the size below `at`",
            layer.name
        ));
        if !frames.is_empty() {
            self.note(format!(
                "{}: text frames/wrapping are not exported (colour, size, origin and alignment only)",
                layer.name
            ));
        }
        let fc = self.srgb_arr(colour, &format!("{field}.colour"))?;
        // Lottie justification: 0 left, 1 right, 2 centre.
        let justify = match frames.first() {
            Some(f) => match f.align {
                crate::document::TextAlign::Left => 0,
                crate::document::TextAlign::Right => 1,
                crate::document::TextAlign::Centre => 2,
            },
            None => 0,
        };
        let doc = json!({
            // Lottie breaks a line on a carriage return.
            "t": text.replace("\r\n", "\r").replace('\n', "\r"),
            "lh": num(f64::from(size_px) * LINE_HEIGHT),
            "f": "",
            "s": num(f64::from(size_px)),
            "fc": fc,
            "j": justify,
        });
        // `at` is in the layer's anchor (`text_origin`): `t.p` is Lottie's
        // text-path options and holds no position.
        Ok(json!({
            "d": {"k": [{"s": doc, "t": 0}]},
        }))
    }

    // ── Shapes ──────────────────────────────────────────────────────────

    fn shape_group(
        &mut self,
        layer: &CompLayer,
        idx: usize,
        path: &VectorPath,
        fill: Option<&VectorPaint>,
        stroke: Option<&VectorStroke>,
    ) -> Result<Value, PixlError> {
        let field = format!("layers[{idx}].kind.path");
        if path.inverted {
            self.note(format!(
                "{}: an inverted vector fill is not exported (filled as stated)",
                layer.name
            ));
        }
        let fr = match path.fill_rule {
            DocFillRule::NonZero => 1,
            DocFillRule::EvenOdd => 2,
        };
        let mut items: Vec<Value> = Vec::new();
        for (si, sp) in path.subpaths.iter().enumerate() {
            match sp.op {
                PathOp::Combine | PathOp::Join => {}
                other => {
                    self.note(format!(
                        "{}: path operation {other:?} on subpath {si} is not exported (subpath skipped)",
                        layer.name
                    ));
                    continue;
                }
            }
            if let Some(v) = self.path_item(layer, idx, si, sp)? {
                items.push(v);
            }
        }
        // The earlier item draws on top: the stroke over its fill.
        if let Some(st) = stroke
            && let Some(v) = self.stroke_item(layer, &field, st)?
        {
            items.push(v);
        }
        if let Some(paint) = fill
            && let Some(v) = self.fill_item(layer, &field, paint, fr)?
        {
            items.push(v);
        }
        items.push(json!({
            "ty": "tr",
            "nm": "Transform",
            "p": {"a": 0, "k": [0, 0]},
            "a": {"a": 0, "k": [0, 0]},
            "s": {"a": 0, "k": [100, 100]},
            "r": {"a": 0, "k": 0},
            "o": {"a": 0, "k": 100},
        }));
        let np = items.len() as i64;
        Ok(json!({
            "ty": "gr",
            "nm": layer.name,
            "np": np,
            "it": items,
        }))
    }

    fn path_item(
        &mut self,
        layer: &CompLayer,
        idx: usize,
        si: usize,
        sp: &Subpath,
    ) -> Result<Option<Value>, PixlError> {
        if sp.knots.is_empty() {
            self.note(format!(
                "{}: subpath {si} has no knots (skipped)",
                layer.name
            ));
            return Ok(None);
        }
        let mut verts: Vec<Value> = Vec::with_capacity(sp.knots.len());
        let mut ins: Vec<Value> = Vec::with_capacity(sp.knots.len());
        let mut outs: Vec<Value> = Vec::with_capacity(sp.knots.len());
        for (ki, k) in sp.knots.iter().enumerate() {
            for (name, p) in [
                ("anchor", k.anchor),
                ("in_ctrl", k.in_ctrl),
                ("out_ctrl", k.out_ctrl),
            ] {
                if !p[0].is_finite() || !p[1].is_finite() {
                    return Err(invalid(
                        &format!("layers[{idx}].kind.path.subpaths[{si}].knots[{ki}].{name}"),
                        "must be finite",
                    ));
                }
            }
            verts.push(arr(&[f64::from(k.anchor[0]), f64::from(k.anchor[1])]));
            ins.push(arr(&[
                f64::from(k.in_ctrl[0] - k.anchor[0]),
                f64::from(k.in_ctrl[1] - k.anchor[1]),
            ]));
            outs.push(arr(&[
                f64::from(k.out_ctrl[0] - k.anchor[0]),
                f64::from(k.out_ctrl[1] - k.anchor[1]),
            ]));
        }
        let _ = layer;
        Ok(Some(json!({
            "ty": "sh",
            "nm": format!("Path {}", si + 1),
            "ks": {"a": 0, "k": {"v": verts, "i": ins, "o": outs, "c": sp.closed}},
        })))
    }

    fn fill_item(
        &mut self,
        layer: &CompLayer,
        field: &str,
        paint: &VectorPaint,
        fr: i64,
    ) -> Result<Option<Value>, PixlError> {
        match paint {
            VectorPaint::Solid(c) => {
                let mut col = self.srgb(*c, &format!("{field}.fill"))?.to_vec();
                col.push(1.0);
                let col = arr(&col);
                Ok(Some(json!({
                    "ty": "fl",
                    "nm": "Fill",
                    "c": {"a": 0, "k": col},
                    "o": {"a": 0, "k": 100},
                    "r": fr,
                })))
            }
            VectorPaint::LinearGradient { .. } => {
                self.note(format!(
                    "{}: a linear-gradient fill is not exported (no fill item)",
                    layer.name
                ));
                Ok(None)
            }
            VectorPaint::RadialGradient { .. } => {
                self.note(format!(
                    "{}: a radial-gradient fill is not exported (no fill item)",
                    layer.name
                ));
                Ok(None)
            }
            VectorPaint::Pattern { .. } => {
                self.note(format!(
                    "{}: a pattern fill is not exported (no fill item)",
                    layer.name
                ));
                Ok(None)
            }
        }
    }

    fn stroke_item(
        &mut self,
        layer: &CompLayer,
        field: &str,
        st: &VectorStroke,
    ) -> Result<Option<Value>, PixlError> {
        if st.align != StrokeAlign::Centre {
            self.note(format!(
                "{}: stroke alignment {:?} is not exported (Lottie strokes are centred)",
                layer.name, st.align
            ));
        }
        if st.width_profile.is_some() {
            self.note(format!(
                "{}: a variable stroke width profile is not exported (uniform width)",
                layer.name
            ));
        }
        let paint_colour = match &st.paint {
            VectorPaint::Solid(c) => *c,
            VectorPaint::LinearGradient { .. } => {
                self.note(format!(
                    "{}: a linear-gradient stroke is not exported (no stroke item)",
                    layer.name
                ));
                return Ok(None);
            }
            VectorPaint::RadialGradient { .. } => {
                self.note(format!(
                    "{}: a radial-gradient stroke is not exported (no stroke item)",
                    layer.name
                ));
                return Ok(None);
            }
            VectorPaint::Pattern { .. } => {
                self.note(format!(
                    "{}: a pattern stroke is not exported (no stroke item)",
                    layer.name
                ));
                return Ok(None);
            }
        };
        if !st.width.is_finite() || st.width <= 0.0 || !st.opacity.is_finite() {
            return Err(invalid(
                &format!("{field}.stroke"),
                "stroke width must be finite and > 0 and opacity finite",
            ));
        }
        let mut colv = self
            .srgb(paint_colour, &format!("{field}.stroke.paint"))?
            .to_vec();
        colv.push(1.0);
        let col = arr(&colv);
        let lc = match st.cap {
            LineCap::Butt => 1,
            LineCap::Round => 2,
            LineCap::Square => 3,
        };
        let lj = match st.join {
            LineJoin::Miter => 1,
            LineJoin::Round => 2,
            LineJoin::Bevel => 3,
        };
        let mut o = json!({
            "ty": "st",
            "nm": "Stroke",
            "c": {"a": 0, "k": col},
            "o": {"a": 0, "k": num(f64::from(st.opacity) * 100.0)},
            "w": {"a": 0, "k": num(f64::from(st.width))},
            "lc": lc,
            "lj": lj,
            "ml": num(f64::from(st.miter_limit)),
        });
        if !st.dashes.is_empty() {
            let mut dashes: Vec<Value> = Vec::new();
            for (di, len) in st.dashes.iter().enumerate() {
                // Document dashes are multiples of the width; Lottie's are px.
                let kind = if di.is_multiple_of(2) { "d" } else { "g" };
                dashes.push(json!({
                    "n": kind,
                    "v": {"a": 0, "k": num(f64::from(*len * st.width))},
                }));
            }
            if st.dash_offset != 0.0 {
                dashes.push(json!({
                    "n": "o",
                    "v": {"a": 0, "k": num(f64::from(st.dash_offset * st.width))},
                }));
            }
            if let Value::Object(m) = &mut o {
                m.insert("d".into(), Value::Array(dashes));
            }
        }
        Ok(Some(o))
    }

    // ── Assets ──────────────────────────────────────────────────────────

    fn image_asset(
        &mut self,
        source: &RasterRef,
        idx: usize,
        layer_name: &str,
    ) -> Result<String, PixlError> {
        let key = raster_key(source);
        if let Some(id) = self.images.get(&key) {
            return Ok(id.clone());
        }
        let n = self.image_counter;
        self.image_counter += 1;
        let id = format!("image_{n}");
        let field = format!("layers[{idx}].kind.source");
        let bytes = mask_run::raster_bytes(source)?;
        let cap = Cap::new(self.limits.as_ref(), &field);
        let (img, _) = mask_run::read_raster_image(source, &field, cap)?;
        let (mime, nm) = match source {
            RasterRef::Png(p) => ("image/png", path_file_name(p, &id)),
            RasterRef::PngBytes(_) => ("image/png", id.clone()),
            RasterRef::Tiff(p) => ("image/tiff", path_file_name(p, &id)),
            RasterRef::TiffBytes(_) => ("image/tiff", id.clone()),
            RasterRef::Jxl(p) => ("image/jxl", path_file_name(p, &id)),
            RasterRef::JxlBytes(_) => ("image/jxl", id.clone()),
        };
        if mime != "image/png" {
            self.note(format!(
                "{layer_name}: embedded asset bytes are {mime} — most Lottie players render PNG/JPEG image assets only"
            ));
        }
        let mut asset = Map::new();
        asset.insert("id".into(), json!(id));
        asset.insert("nm".into(), json!(nm));
        asset.insert("u".into(), json!(""));
        asset.insert(
            "p".into(),
            json!(format!("data:{mime};base64,{}", base64_encode(&bytes))),
        );
        asset.insert("e".into(), json!(1));
        asset.insert("w".into(), json!(img.width));
        asset.insert("h".into(), json!(img.height));
        self.assets.push(Value::Object(asset));
        self.images.insert(key, id.clone());
        Ok(id)
    }

    fn ensure_precomp(
        &mut self,
        target: &str,
        depth: usize,
        stack: &mut Vec<String>,
    ) -> Result<String, PixlError> {
        if let Some(id) = self.asset_ids.get(target) {
            return Ok(id.clone());
        }
        if depth + 1 > MAX_COMP_DEPTH {
            let mut chain = stack.clone();
            chain.push(target.to_string());
            return Err(invalid(
                "graph",
                format!(
                    "comp nesting past {MAX_COMP_DEPTH} levels: {} — flatten the CompRef chain",
                    chain.join(" -> ")
                ),
            ));
        }
        let Some(target_comp) = self.resolve(target) else {
            return Err(invalid(
                "library",
                format!("CompRef target comp {target:?} is not in the library"),
            ));
        };
        let id = self.allocate_comp_id(target);
        self.asset_ids.insert(target.to_string(), id.clone());
        stack.push(target.to_string());
        let layers = self.convert_layers(target_comp, depth + 1, stack);
        stack.pop();
        let layers = layers?;
        self.comps_total += 1;
        let mut asset = Map::new();
        asset.insert("id".into(), json!(id));
        asset.insert("nm".into(), json!(target_comp.name));
        asset.insert("fr".into(), num(self.fps_f64));
        asset.insert("w".into(), json!(target_comp.width));
        asset.insert("h".into(), json!(target_comp.height));
        asset.insert("ip".into(), json!(self.ip));
        asset.insert("op".into(), json!(self.op));
        asset.insert("layers".into(), Value::Array(layers));
        self.assets.push(Value::Object(asset));
        Ok(id)
    }

    fn allocate_comp_id(&mut self, name: &str) -> String {
        let san: String = name
            .chars()
            .map(|c| {
                if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                    c
                } else {
                    '_'
                }
            })
            .collect();
        let base = if san.is_empty() {
            "comp".to_string()
        } else {
            san
        };
        let first = format!("comp_{base}");
        if !self.used_ids.contains(&first) {
            self.used_ids.insert(first.clone());
            return first;
        }
        let mut n = 2usize;
        loop {
            let cand = format!("comp_{base}_{n}");
            if !self.used_ids.contains(&cand) {
                self.used_ids.insert(cand.clone());
                return cand;
            }
            n += 1;
        }
    }

    // ── Anchor ──────────────────────────────────────────────────────────

    /// `ks.a`. The document transform is `R(S·q − a) + a + offset` and
    /// Lottie's is `p + R·S·(u − a')`: with `p = a + offset` and the layer's
    /// point `q = u + origin`, `a' = a / S − origin`. A moving scale about a
    /// non-zero anchor moves `a'`: a key on every frame of the scale's keys
    /// inside the exported range. A scale of 0 draws nothing whatever `a'`
    /// is, so `a` stands undivided there.
    fn anchor_prop(
        &mut self,
        anchor: [f64; 2],
        origin: [f64; 2],
        scale: &[DimSrc],
        track: Option<&Track<[f32; 2]>>,
        field: &str,
    ) -> Result<Value, PixlError> {
        let about = |percent: [f64; 2]| {
            [0, 1].map(|d| {
                let s = percent[d] / 100.0;
                let a = if s.abs() < 1e-6 {
                    anchor[d]
                } else {
                    anchor[d] / s
                };
                a - origin[d]
            })
        };
        let moves = [0, 1].map(|d| matches!(scale[d], DimSrc::Animated(_)) && anchor[d] != 0.0);
        let still = [0, 1].map(|d| scale[d].static_value());
        let keys = track.map_or(&[][..], |t| t.keys.as_slice());
        let (Some(track), Some(first), Some(last), true) =
            (track, keys.first(), keys.last(), moves.contains(&true))
        else {
            return Ok(anim_static(&about(still)));
        };
        let from = first.at.frame_index(self.fps).clamp(self.ip, self.op);
        let to = last.at.frame_index(self.fps).clamp(from, self.op);
        let count = usize::try_from(to.abs_diff(from)).unwrap_or(usize::MAX);
        let count = count.saturating_add(1);
        if count > MAX_KEYFRAMES.saturating_sub(self.keyframes_total) {
            return Err(invalid(
                field,
                format!("past {MAX_KEYFRAMES} emitted keyframes — split the animation"),
            ));
        }
        let fps = self.fps.fps;
        let at = |frame: i64| {
            let t = Time::seconds(Rational {
                num: frame.saturating_mul(fps.den),
                den: fps.num,
            });
            let v = track.sample(t).unwrap_or(first.value);
            about([0, 1].map(|d| match scale[d] {
                DimSrc::Animated(_) => f64::from(v[d]) * 100.0,
                DimSrc::Static(_) => still[d],
            }))
        };
        if count == 1 {
            return Ok(anim_static(&at(from)));
        }
        self.keyframes_total += count;
        let third = |v: f64| json!({"x": [num(v), num(v)], "y": [num(v), num(v)]});
        let mut out = Vec::with_capacity(count);
        for frame in from..=to {
            self.cancel.check("lottie")?;
            let mut key = Map::new();
            key.insert("t".into(), json!(frame));
            key.insert("s".into(), arr(&at(frame)));
            if frame < to {
                key.insert("o".into(), third(1.0 / 3.0));
                key.insert("i".into(), third(2.0 / 3.0));
            }
            out.push(Value::Object(key));
        }
        Ok(json!({"a": 1, "k": out}))
    }

    // ── Animation → keyframes ───────────────────────────────────────────

    fn build_prop(&mut self, src: &DimSrc, field: &str) -> Result<Value, PixlError> {
        match src {
            DimSrc::Static(v) => Ok(anim_static_scalar(v[0])),
            DimSrc::Animated(_) => {
                let dims = vec![self.dim_keys(src, field)?];
                self.emit_keyed(dims, field)
            }
        }
    }

    fn build_prop2(&mut self, srcs: &[DimSrc], field: &str) -> Result<Value, PixlError> {
        // One `{a, k}` per property; a mixed animated/static pair keys
        // the static dimension at the track's times.
        let any_animated = srcs.iter().any(|s| matches!(s, DimSrc::Animated(_)));
        if !any_animated {
            let vals: Vec<f64> = srcs.iter().map(|s| s.static_value()).collect();
            return Ok(anim_static(&vals));
        }
        let mut tracks: Vec<Vec<DimKey>> = Vec::with_capacity(srcs.len());
        for s in srcs {
            tracks.push(self.dim_keys(s, field)?);
        }
        self.emit_keyed(tracks, field)
    }

    fn dim_keys(&mut self, src: &DimSrc, field: &str) -> Result<Vec<DimKey>, PixlError> {
        match src {
            DimSrc::Animated(tracks) => self.track_keys(&tracks[0], field),
            DimSrc::Static(v) => Ok(vec![DimKey {
                frame: 0,
                at: Time::ZERO,
                values: [v[0], 0.0],
                in_handle: (0.0, 0.0),
                out_handle: (0.0, 0.0),
                from_track: false,
            }]),
        }
    }

    fn track_keys(&mut self, track: &Track<f64>, field: &str) -> Result<Vec<DimKey>, PixlError> {
        let curve = BezierCurve::from_track(track).map_err(|e| remap_field(e, field))?;
        let mut out: Vec<DimKey> = Vec::with_capacity(curve.keys.len());
        for k in &curve.keys {
            out.push(DimKey {
                frame: k.at.frame_index(self.fps),
                at: k.at,
                values: [k.value, 0.0],
                in_handle: k.in_handle,
                out_handle: k.out_handle,
                from_track: true,
            });
        }
        Ok(out)
    }

    fn emit_keyed(&mut self, dims: Vec<Vec<DimKey>>, field: &str) -> Result<Value, PixlError> {
        // Dimensions share their key times when they come from one vec2
        // track; a static dimension rides the animated one's times.
        let animated_times: Vec<Time> = dims
            .iter()
            .flat_map(|d| d.iter().filter(|k| k.from_track).map(|k| k.at))
            .collect();
        let times: Vec<Time> = {
            let mut seen: Vec<Time> = Vec::new();
            for t in animated_times {
                if !seen.contains(&t) {
                    seen.push(t);
                }
            }
            seen
        };
        if times.is_empty() {
            let vals: Vec<f64> = dims
                .iter()
                .map(|d| d.first().map_or(0.0, |k| k.values[0]))
                .collect();
            return Ok(if vals.len() == 1 {
                anim_static_scalar(vals[0])
            } else {
                anim_static(&vals)
            });
        }
        // Materialise every dimension at the shared times.
        let ndims = dims.len();
        let mut per_dim: Vec<Vec<DimKey>> = Vec::with_capacity(ndims);
        for d in &dims {
            if d.iter().any(|k| k.from_track) {
                per_dim.push(d.clone());
            } else {
                let v = d.first().map_or(0.0, |k| k.values[0]);
                per_dim.push(
                    times
                        .iter()
                        .map(|&at| DimKey {
                            frame: at.frame_index(self.fps),
                            at,
                            values: [v, 0.0],
                            in_handle: (0.0, 0.0),
                            out_handle: (0.0, 0.0),
                            from_track: false,
                        })
                        .collect(),
                );
            }
        }
        // Collapse duplicate frames, keeping the later key (stated).
        let mut collapsed: Vec<Vec<DimKey>> = Vec::with_capacity(ndims);
        for d in &per_dim {
            let mut kept: Vec<DimKey> = Vec::with_capacity(d.len());
            for k in d {
                if let Some(last) = kept.last_mut() {
                    let last_key: &mut DimKey = last;
                    if last_key.frame == k.frame {
                        *last_key = *k;
                        continue;
                    }
                }
                kept.push(*k);
            }
            collapsed.push(kept);
        }
        let frames: Vec<i64> = collapsed
            .first()
            .map_or_else(Vec::new, |d| d.iter().map(|k| k.frame).collect());
        if frames.len() <= 1 {
            let vals: Vec<f64> = collapsed
                .iter()
                .map(|d| d.first().map_or(0.0, |k| k.values[0]))
                .collect();
            return Ok(if vals.len() == 1 {
                anim_static_scalar(vals[0])
            } else {
                anim_static(&vals)
            });
        }
        self.keyframes_total += frames.len();
        if self.keyframes_total > MAX_KEYFRAMES {
            return Err(invalid(
                field,
                format!("past {MAX_KEYFRAMES} emitted keyframes — split the animation"),
            ));
        }
        let mut keys: Vec<Value> = Vec::with_capacity(frames.len());
        for ki in 0..frames.len() {
            let mut obj = Map::new();
            obj.insert("t".into(), json!(frames[ki]));
            let vals: Vec<f64> = collapsed.iter().map(|d| d[ki].values[0]).collect();
            obj.insert("s".into(), arr(&vals));
            // Both tangents of a segment stand on the key it leaves.
            if ki + 1 < frames.len() {
                let seg = (frames[ki + 1] - frames[ki]) as f64;
                let (tx, ty) = self.tangents(&collapsed, ki, false, seg);
                obj.insert("o".into(), json!({"x": arr(&tx), "y": arr(&ty)}));
                let (tx, ty) = self.tangents(&collapsed, ki + 1, true, seg);
                obj.insert("i".into(), json!({"x": arr(&tx), "y": arr(&ty)}));
            }
            keys.push(Value::Object(obj));
        }
        Ok(json!({"a": 1, "k": keys}))
    }

    /// Normalised temporal tangents for one segment, per dimension:
    /// outgoing point `(out_dt·fps/seg_frames, out_dv/Δv)`, incoming
    /// point `(1 + in_dt·fps/seg_frames, 1 + in_dv/Δv)` (module docs);
    /// a zero Δv normalises its y to the endpoint (0 out, 1 in).
    fn tangents(
        &self,
        collapsed: &[Vec<DimKey>],
        ki: usize,
        incoming: bool,
        seg_frames: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let mut tx = Vec::with_capacity(collapsed.len());
        let mut ty = Vec::with_capacity(collapsed.len());
        for d in collapsed {
            let (handle, dv) = if incoming {
                let h = d[ki].in_handle;
                (h, d[ki].values[0] - d[ki - 1].values[0])
            } else {
                let h = d[ki].out_handle;
                (h, d[ki + 1].values[0] - d[ki].values[0])
            };
            let x_frames = handle.0 * self.fps_f64;
            let (x, y) = if incoming {
                (
                    1.0 + x_frames / seg_frames,
                    if dv == 0.0 { 1.0 } else { 1.0 + handle.1 / dv },
                )
            } else if dv == 0.0 {
                (x_frames / seg_frames, 0.0)
            } else {
                (x_frames / seg_frames, handle.1 / dv)
            };
            tx.push(x);
            ty.push(y);
        }
        (tx, ty)
    }
}

/// The layer point Lottie's own origin stands on. A text's is its first
/// line's baseline at the side it is justified to, where the document states
/// the top left of the em box; everything else shares the layer's.
fn text_origin(kind: &CompKind) -> [f64; 2] {
    let CompKind::Document(dl) = kind else {
        return [0.0; 2];
    };
    let DocumentLayerKind::Text {
        at,
        size_px,
        frames,
        ..
    } = &dl.kind
    else {
        return [0.0; 2];
    };
    let across = frames.first().map_or(0.0, |f| {
        let part = match f.align {
            crate::document::TextAlign::Left => 0.0,
            crate::document::TextAlign::Centre => 0.5,
            crate::document::TextAlign::Right => 1.0,
        };
        part * f64::from(f.rect[2])
    });
    [
        f64::from(at[0]) + across,
        f64::from(at[1]) + TEXT_ASCENT * f64::from(*size_px),
    ]
}

/// One dimension's keyframe source: a track already converted into
/// Lottie units, or one static value.
#[derive(Debug, Clone)]
enum DimSrc {
    Static(Vec<f64>),
    Animated(Vec<Track<f64>>),
}

impl DimSrc {
    fn static_value(&self) -> f64 {
        match self {
            DimSrc::Static(v) => v.first().copied().unwrap_or(0.0),
            DimSrc::Animated(tr) => tr
                .first()
                .and_then(|t| t.keys.first())
                .map_or(0.0, |k| k.value),
        }
    }
}

/// One key of one dimension, pre-collapse.
#[derive(Debug, Clone, Copy)]
struct DimKey {
    frame: i64,
    at: Time,
    values: [f64; 2],
    in_handle: (f64, f64),
    out_handle: (f64, f64),
    from_track: bool,
}

fn scalar_track(tr: &Track<f32>, conv: impl Fn(f32) -> f64) -> Track<f64> {
    Track {
        keys: tr
            .keys
            .iter()
            .map(|k| Keyframe {
                at: k.at,
                value: conv(k.value),
                easing: k.easing,
            })
            .collect(),
    }
}

fn vec2_dim_track(tr: &Track<[f32; 2]>, dim: usize, conv: impl Fn(f32) -> f64) -> Track<f64> {
    Track {
        keys: tr
            .keys
            .iter()
            .map(|k| Keyframe {
                at: k.at,
                value: conv(k.value[dim]),
                easing: k.easing,
            })
            .collect(),
    }
}

fn blend_to_lottie(mode: BlendMode) -> Option<i64> {
    // The AE/Lottie blend-mode indices Bodymovin writes.
    Some(match mode {
        BlendMode::Normal => 0,
        BlendMode::Multiply => 1,
        BlendMode::Screen => 2,
        BlendMode::Overlay => 3,
        BlendMode::Darken => 4,
        BlendMode::Lighten => 5,
        BlendMode::ColourDodge => 6,
        BlendMode::ColourBurn => 7,
        BlendMode::HardLight => 8,
        BlendMode::SoftLight => 9,
        BlendMode::Difference => 10,
        BlendMode::Exclusion => 11,
        BlendMode::Hue => 12,
        BlendMode::Saturation => 13,
        BlendMode::Colour => 14,
        BlendMode::Luminosity => 15,
        _ => return None,
    })
}

fn path_file_name(p: &str, fallback: &str) -> String {
    std::path::Path::new(p)
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| fallback.to_string())
}

fn raster_key(source: &RasterRef) -> String {
    match source {
        RasterRef::Png(p) | RasterRef::Tiff(p) | RasterRef::Jxl(p) => {
            format!("{}:{p}", source.variant_name())
        }
        RasterRef::PngBytes(b) | RasterRef::TiffBytes(b) | RasterRef::JxlBytes(b) => {
            // FNV-1a over the bytes: content identity for embedding.
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            for &x in b {
                h ^= u64::from(x);
                h = h.wrapping_mul(0x0000_0100_0000_01b3);
            }
            format!("{}:{}:{}", source.variant_name(), b.len(), h)
        }
    }
}

/// Standard base64 (with padding), hand-rolled: the crate carries a
/// decoder (`svg_import`) but no encoder.
fn base64_encode(bytes: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = u32::from(chunk[0]);
        let b1 = u32::from(*chunk.get(1).unwrap_or(&0));
        let b2 = u32::from(*chunk.get(2).unwrap_or(&0));
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[(n >> 18) as usize & 63] as char);
        out.push(ALPHABET[(n >> 12) as usize & 63] as char);
        out.push(if chunk.len() > 1 {
            ALPHABET[(n >> 6) as usize & 63] as char
        } else {
            '='
        });
        out.push(if chunk.len() > 2 {
            ALPHABET[n as usize & 63] as char
        } else {
            '='
        });
    }
    out
}

// ── Pose and validation helpers ────────────────────────────────────────────

/// A layer's base pose: the wrapped document layer's, identity for
/// Null/CompRef, with a stated `transform4` decomposed over it
/// (anchor 0; shear/perspective refused by `layers[i].transform4`).
fn base_values(layer: &CompLayer, idx: usize) -> Result<Values, PixlError> {
    let field = format!("layers[{idx}]");
    let mut v = match &layer.kind {
        CompKind::Document(dl) => Values {
            opacity: dl.opacity,
            offset: dl.transform.offset,
            scale: dl.transform.scale,
            rotation: dl.transform.rotation_degrees,
            anchor: dl.transform.anchor,
        },
        CompKind::Null
        | CompKind::CompRef(_)
        | CompKind::Light(_)
        | CompKind::Mesh(_)
        | CompKind::Extrude { .. } => Values {
            opacity: 1.0,
            offset: [0.0, 0.0],
            scale: [1.0, 1.0],
            rotation: 0.0,
            anchor: [0.0, 0.0],
        },
    };
    for (name, x) in [
        ("opacity", v.opacity),
        ("offset[0]", v.offset[0]),
        ("offset[1]", v.offset[1]),
        ("scale[0]", v.scale[0]),
        ("scale[1]", v.scale[1]),
        ("rotation_degrees", v.rotation),
        ("anchor[0]", v.anchor[0]),
        ("anchor[1]", v.anchor[1]),
    ] {
        if !x.is_finite() {
            return Err(invalid(
                &format!("{field}.transform.{name}"),
                format!("must be finite, got {x}"),
            ));
        }
    }
    if !(0.0..=1.0).contains(&v.opacity) {
        return Err(invalid(
            &format!("{field}.opacity"),
            format!("must be within 0..=1, got {}", v.opacity),
        ));
    }
    if let Some(m) = layer.transform4 {
        let (m00, m01, m10, m11) = (
            f64::from(m[0]),
            f64::from(m[4]),
            f64::from(m[1]),
            f64::from(m[5]),
        );
        let sx = m00.hypot(m10);
        let sy_mag = m01.hypot(m11);
        let det = m00 * m11 - m01 * m10;
        let dot = m00 * m01 + m10 * m11;
        let tol = 1e-4 * sx * sy_mag + 1e-12;
        if sx == 0.0 || sy_mag == 0.0 || dot.abs() > tol {
            return Err(invalid(
                &format!("{field}.transform4"),
                "the 2D part shears (its columns are not orthogonal), and Lottie states no shear — state a transform4 without shear",
            ));
        }
        let sy = if det < 0.0 { -sy_mag } else { sy_mag };
        v.offset = [m[12], m[13]];
        v.scale = [sx as f32, sy as f32];
        v.rotation = m10.atan2(m00).to_degrees() as f32;
        v.anchor = [0.0, 0.0];
    }
    Ok(v)
}
