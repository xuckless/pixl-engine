//! A Lottie (Bodymovin JSON) animation as a [`Graph`]: every layer's nodes with
//! its keyframes as curves.
//!
//! - **Pose:** a layer's `ks` is one `Transform3` (anchor, position, scale,
//!   rotation: the same product), its parent's on the `parent` port.
//! - **Shapes:** each path is a `PathLiteral` whose knots are the curves'
//!   leaves, cut by `TrimPath`, gathered and moved to the canvas by
//!   `PathGroup` (an outline by `PathOutlineStroke` before it moves), and drawn
//!   by `VectorFill`: sharp at any scale, nothing is resampled.
//! - **Gradients** are `RampFill`s that move with their shape, seen through it.
//! - **Text** is set line by line in the fonts the request names for the
//!   file's, and drawn as paths.
//! - **Pictures:** an embedded PNG or JPEG is a `Still` through `Place`, a
//!   precomposition a `Subgraph` (a `Retime` when it starts late or is
//!   stretched) through `Place`.
//! - **Masks and mattes** are planes on the layer's `Composite`; the layer's
//!   opacity is its `opacity` curve, 0 outside `ip..op`.
//!
//! **Keys.** A number animated by itself keeps its own keys and easing. Where
//! one leaf depends on several numbers, or on one through a formula (a colour
//! into linear light, an opacity held to its range, a rectangle's corners, a
//! curved motion path), it has a key on every frame instead: exact on frames,
//! straight between them.
//!
//! Colours are sRGB in the file and linear PixlRGB in the graph. Whatever is
//! not taken is in `skipped`: effects, layer styles, 3D layers, expressions,
//! text animators, auto-orient, and the shape modifiers other than trimming and
//! repeating.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;
use std::sync::Arc;

use serde_json::Value as Json;

use super::document::{plain_span, text_outline};
use super::layered_files::{still_key, tag};
use super::{LowerBuilder, leaf};
use crate::cancel::{Cancel, CancelToken};
use crate::color::cms::SpaceMove;
use crate::color::grade::{Blend, BlendMode, GradeSpace};
use crate::color::mask::MaskMode;
use crate::color::{ColourSpaceRef, RenderingIntent};
use crate::document::{
    FillRule, Knot, LineCap, LineJoin, PathOp, StrokeAlign, Subpath, VectorPaint, VectorPath,
    VectorStroke,
};
use crate::error::PixlError;
use crate::graph::curve::{Curve, Interp, Key, ParamCurve};
use crate::graph::nodes::anim::trim_path::TrimPath;
use crate::graph::nodes::comp::alpha_to_plane::AlphaToPlane;
use crate::graph::nodes::comp::encoded_luma_to_plane::EncodedLumaToPlane;
use crate::graph::nodes::composite::Composite;
use crate::graph::nodes::crop::Crop;
use crate::graph::nodes::document::canvas_rect;
use crate::graph::nodes::document::path_group::{PathGroup, PathMeeting};
use crate::graph::nodes::document::path_literal::PathLiteral;
use crate::graph::nodes::document::path_offset::PathOffset;
use crate::graph::nodes::document::path_outline_stroke::PathOutlineStroke;
use crate::graph::nodes::document::plane_blur::PlaneBlur;
use crate::graph::nodes::document::ramp_fill::{RampFill, RampShape, RampSpread, RampStop};
use crate::graph::nodes::document::vector_fill::VectorFill;
use crate::graph::nodes::pipeline::SourceColour;
use crate::graph::nodes::place::Place;
use crate::graph::nodes::planes::plane_combine::PlaneCombine;
use crate::graph::nodes::planes::plane_invert::PlaneInvert;
use crate::graph::nodes::planes::plane_opacity::PlaneOpacity;
use crate::graph::nodes::retime::Retime;
use crate::graph::nodes::still::Still;
use crate::graph::nodes::subgraph::Subgraph;
use crate::graph::nodes::text::text_layout::Frame;
use crate::graph::nodes::time::time_remap::TimeRemap;
use crate::graph::nodes::transform3::Transform3;
use crate::graph::{Graph, NodeKind, Uid};
use crate::image::Image;
use crate::limits::{Cap, Limits};
use crate::request::{InputFormat, Resampler, Source};
use crate::svg_import::UnknownFamily;
use crate::text::layout::{Alignment, BoxHeight, JustifyGaps, LastLine, LineHeight};
use crate::time::{FrameRate, Rational, Speed, Time};

/// The most layers and shape items read, a precomposition's and a repeater's
/// counted each time they are drawn.
const MAX_LAYERS: usize = 100_000;
/// The most curve keys, numbers held constant and path references made: what
/// one file's repeaters, styles and copies can multiply.
const MAX_VALUES: usize = 4_000_000;
/// The most groups and repeater copies one shape stands under. Real files use
/// a handful; each is a level of recursion.
const MAX_CHAIN: usize = 64;
/// The most colour and alpha stops one gradient states (each stretch is cut
/// into [`RAMP_CUTS`] pieces).
const MAX_STOPS: usize = 256;
/// The most vertices one Bézier path states; traced artwork runs to thousands.
const MAX_VERTICES: usize = 20_000;
/// The deepest precompositions nest.
const MAX_DEPTH: usize = 16;
/// The most copies one repeater makes.
const MAX_COPIES: f64 = 10_000.0;
/// The longest line of parents followed.
const MAX_PARENTS: usize = 256;

/// What one [`graph_from_lottie`] reads.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LottieImportRequest {
    /// The JSON (a `.lottie` archive is not unpacked).
    pub source: Source,
    /// Samples the pictures and precompositions a layer places. `Ai` is
    /// refused by `resampler`.
    pub resampler: Resampler,
    /// The pictures the file names but does not hold. One it names that is not
    /// here is left out and listed.
    pub pictures: Vec<LottiePicture>,
    /// How the file's font names become the caller's.
    pub fonts: LottieFonts,
    /// The largest canvas or picture allowed; `None` states no cap.
    pub limits: Option<Limits>,
    /// Looked at between layers.
    #[serde(skip)]
    pub cancel: Option<Arc<CancelToken>>,
}

/// One picture outside the file. Its colour is its own profile's, or sRGB
/// where it states none.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LottiePicture {
    /// The `id` of the asset it is.
    pub id: String,
    /// The picture file's bytes or path.
    pub source: Source,
    /// The picture's format; it is never sniffed.
    pub format: InputFormat,
}

/// The caller's table from the names of a Lottie file's fonts to the keys of
/// `Resources::fonts`. No font is looked for and none stands in for another.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LottieFonts {
    /// At most one row a name.
    pub rows: Vec<LottieFont>,
    /// What a text in a font with no row does (refused by `fonts.rows`).
    pub unknown: UnknownFamily,
}

/// One row of [`LottieFonts`].
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LottieFont {
    /// The name the file's text states (its `fName`: `Inter-Bold`).
    pub name: String,
    /// The key in `Resources::fonts` the text is shaped with.
    pub font: String,
    /// Ordered fallback keys for characters `font` does not cover.
    pub fallback_fonts: Vec<String>,
}

/// The animation as a graph; see [`graph_from_lottie`].
pub struct LottieImportReport {
    /// One output, `picture`, on a transparent canvas.
    pub graph: Graph,
    /// The canvas width in pixels.
    pub width: u32,
    /// The canvas height in pixels.
    pub height: u32,
    /// The animation's frame rate.
    pub rate: FrameRate,
    /// The first moment shown, and the one after the last.
    pub start: Time,
    /// The moment after the last one shown.
    pub end: Time,
    /// The embedded pictures, for `Resources::stills`.
    pub stills: HashMap<String, Arc<Image>>,
    /// Everything the file holds that the graph does not, with its layer.
    pub skipped: Vec<String>,
}

/// A Lottie animation as a graph (see the module). Refused by `source` when
/// it is not JSON, has no size or frame rate, or holds over a million of
/// anything; by `limits` when its canvas or a picture is too large; by
/// `pictures[i].id` or `fonts.rows[i].name` when two rows are of one name or a
/// picture is of no asset.
pub fn graph_from_lottie(
    request: LottieImportRequest,
    namespace: Uid,
) -> Result<LottieImportReport, PixlError> {
    let cancel = Cancel::of(request.cancel.as_ref());
    cancel.check("lottie import")?;
    if request.resampler == Resampler::Ai {
        return Err(PixlError::invalid(
            "resampler",
            "a placed picture is sampled through a kernel, not a model",
        ));
    }
    if let Some(l) = &request.limits {
        l.validate("limits")?;
    }
    let (bytes, _) = crate::read_source(request.source)?;
    let file: Json = serde_json::from_slice(&bytes)
        .map_err(|e| PixlError::invalid("source", format!("not JSON: {e}")))?;
    let refuse =
        |what: &str| PixlError::invalid("source", format!("the animation states no {what}"));
    let size = |key: &str| number(&file, key).filter(|v| (1.0..=1e6).contains(v));
    let canvas = match (size("w"), size("h")) {
        (Some(w), Some(h)) => [w.round() as u32, h.round() as u32],
        _ => return Err(refuse("width and height")),
    };
    Cap::new(request.limits.as_ref(), "limits").check(canvas[0].into(), canvas[1].into())?;
    let rate = number(&file, "fr")
        .filter(|v| (0.01..=1000.0).contains(v))
        .and_then(rate_of)
        .ok_or_else(|| refuse("frame rate"))?;
    let layers = file
        .get("layers")
        .and_then(Json::as_array)
        .ok_or_else(|| refuse("layers"))?;
    let assets = assets_of(&file);
    let mut names = HashSet::new();
    for (i, p) in request.pictures.iter().enumerate() {
        if !assets.contains_key(p.id.as_str()) || !names.insert(p.id.as_str()) {
            return Err(PixlError::invalid(
                &format!("pictures[{i}].id"),
                format!("the file has no asset {:?}, or an earlier row is it", p.id),
            ));
        }
    }
    let mut names = HashSet::new();
    for (i, f) in request.fonts.rows.iter().enumerate() {
        if !names.insert(f.name.as_str()) {
            return Err(PixlError::invalid(
                &format!("fonts.rows[{i}].name"),
                format!("an earlier row is {:?} too", f.name),
            ));
        }
    }
    let mut lowering = Lowering {
        clock: Clock { rate },
        assets,
        pictures: &request.pictures,
        fonts: &request.fonts,
        to_linear: Rc::new(SpaceMove::out_of_named(
            &ColourSpaceRef::Srgb,
            3,
            RenderingIntent::RelativeColorimetric,
            false,
        )?),
        resampler: request.resampler,
        limits: request.limits.as_ref(),
        cancel,
        b: LowerBuilder::new(namespace),
        canvas,
        made: 0,
        layers: 0,
        values: 0,
        stills: HashMap::new(),
        assets_read: HashMap::new(),
        stills_made: HashMap::new(),
        picture_pixels: 0,
        skipped: Vec::new(),
        noted: HashSet::new(),
    };
    let picture = lowering.comp(layers, 0)?;
    let clock = lowering.clock;
    Ok(LottieImportReport {
        graph: lowering.b.finish(&[("picture", picture)]),
        width: canvas[0],
        height: canvas[1],
        rate,
        start: clock.time(number(&file, "ip").unwrap_or(0.0)),
        end: clock.time(number(&file, "op").unwrap_or(0.0)),
        stills: lowering.stills,
        skipped: lowering.skipped,
    })
}

// ── Reading ──────────────────────────────────────────────────────────────────

fn number(v: &Json, key: &str) -> Option<f64> {
    v.get(key).and_then(Json::as_f64).filter(|v| v.is_finite())
}

fn whole(v: &Json, key: &str) -> Option<i64> {
    number(v, key).map(|v| v as i64)
}

fn set(v: &Json, key: &str) -> bool {
    match v.get(key) {
        Some(Json::Bool(b)) => *b,
        Some(other) => other.as_f64().is_some_and(|n| n != 0.0),
        None => false,
    }
}

/// A number, or an array of them.
fn numbers(v: &Json) -> Option<Vec<f64>> {
    match v {
        Json::Array(a) => a.iter().map(Json::as_f64).collect(),
        other => other.as_f64().map(|n| vec![n]),
    }
}

fn assets_of(file: &Json) -> HashMap<&str, &Json> {
    let assets = file.get("assets").and_then(Json::as_array);
    assets
        .into_iter()
        .flatten()
        .filter_map(|a| Some((a.get("id")?.as_str()?, a)))
        .collect()
}

/// A stated rate as a fraction: a whole one, an NTSC one, or in thousandths.
fn rate_of(fr: f64) -> Option<FrameRate> {
    let near = |v: f64| (v - v.round()).abs() < 1e-3 && v.round() >= 1.0;
    if near(fr) {
        FrameRate::new(fr.round() as i64, 1)
    } else if near(fr * 1.001) {
        FrameRate::new((fr * 1.001).round() as i64 * 1000, 1001)
    } else {
        FrameRate::new((fr * 1000.0).round().max(1.0) as i64, 1000)
    }
}

/// Frame numbers as times.
#[derive(Clone, Copy)]
struct Clock {
    rate: FrameRate,
}

impl Clock {
    /// The time of `frame`, to a thousandth of a frame.
    fn time(self, frame: f64) -> Time {
        let thousandths = (frame.clamp(-1e8, 1e8) * 1000.0).round() as i64;
        let fps = self.rate.fps;
        Time::seconds(Rational {
            num: thousandths * fps.den,
            den: fps.num * 1000,
        })
    }

    fn frame(self, t: Time) -> f64 {
        t.to_f64() * self.rate.fps.num as f64 / self.rate.fps.den as f64
    }
}

/// A scale smaller than this draws nothing.
const NOTHING: f64 = 1e-6;

/// A number over time: `Constant` or `Keys`.
#[derive(Clone)]
struct Anim(Curve);

impl Anim {
    fn of(v: f64) -> Anim {
        Anim(Curve::Constant(v))
    }

    fn at(&self, t: Time) -> f64 {
        // Neither kind reads another node, so neither refuses.
        self.0.sample(t, "", &mut |_| Ok(0.0)).unwrap_or(0.0)
    }

    fn keys(&self) -> &[Key] {
        match &self.0 {
            Curve::Keys(k) => k,
            Curve::Constant(_) | Curve::Expr { .. } | Curve::Driven(_) => &[],
        }
    }

    fn still(&self) -> Option<f64> {
        self.keys().is_empty().then(|| self.at(Time::ZERO))
    }

    /// Whether it can come within [`NOTHING`] of 0: a Bézier stays between
    /// its control values.
    fn reaches_zero(&self) -> bool {
        let near =
            |of: &[f64]| of.iter().any(|v| *v <= NOTHING) && of.iter().any(|v| *v >= -NOTHING);
        match self.keys() {
            [] => self.at(Time::ZERO).abs() < NOTHING,
            [only] => near(&[only.value]),
            keys => keys.array_windows().any(|w @ [a, b]| match a.interp {
                Interp::Bezier { out, in_ } => {
                    near(&[a.value, a.value + out[1], b.value + in_[1], b.value])
                }
                Interp::Linear | Interp::EqualPower => near(&[a.value, b.value]),
                Interp::Step => w.iter().any(|k| k.value.abs() < NOTHING),
            }),
        }
    }

    /// Times `k`, keys and handles alike.
    fn scaled(&self, k: f64) -> Anim {
        Anim(match &self.0 {
            Curve::Keys(keys) => Curve::Keys(
                keys.iter()
                    .map(|key| Key {
                        at: key.at,
                        value: key.value * k,
                        interp: match key.interp {
                            Interp::Bezier { out, in_ } => Interp::Bezier {
                                out: [out[0], out[1] * k],
                                in_: [in_[0], in_[1] * k],
                            },
                            Interp::Step => Interp::Step,
                            Interp::Linear => Interp::Linear,
                            Interp::EqualPower => Interp::EqualPower,
                        },
                    })
                    .collect(),
            ),
            Curve::Constant(_) | Curve::Expr { .. } | Curve::Driven(_) => {
                Curve::Constant(self.at(Time::ZERO) * k)
            }
        })
    }

    /// The value the payload holds, and the curve on `path` when it moves.
    fn on(&self, path: &str, curves: &mut Vec<ParamCurve>) -> f64 {
        if !self.keys().is_empty() {
            curves.push(leaf(path, self.0.clone()));
        }
        self.at(Time::ZERO)
    }
}

/// A shape's fill or stroke, and the paths it draws in its own group's space.
struct Style<'j> {
    item: &'j Json,
    is_stroke: bool,
    /// What moves it, the outermost first.
    chain: Vec<Step<'j>>,
    paths: Vec<Uid>,
}

/// One transform a shape stands under.
#[derive(Clone, Copy)]
enum Step<'j> {
    /// A group's `tr`.
    Group(&'j Json),
    /// The `nth` copy (from 0) of a repeater item.
    Copy { item: &'j Json, nth: usize },
}

/// What a style paints with.
enum Paint {
    /// Linear PixlRGB, and its leaves.
    Colour([f32; 3], Vec<ParamCurve>),
    /// A picture, seen through the shape.
    Ramp(Uid),
}

/// One number of a shape's knots: anchor, in and out, x then y.
const KNOT: [&str; 6] = [
    "anchor/0",
    "anchor/1",
    "in_ctrl/0",
    "in_ctrl/1",
    "out_ctrl/0",
    "out_ctrl/1",
];

struct Lowering<'a> {
    clock: Clock,
    assets: HashMap<&'a str, &'a Json>,
    pictures: &'a [LottiePicture],
    fonts: &'a LottieFonts,
    to_linear: Rc<SpaceMove>,
    resampler: Resampler,
    limits: Option<&'a Limits>,
    cancel: Cancel<'a>,
    /// The nodes so far (a precomposition's in a builder of its own).
    b: LowerBuilder,
    canvas: [u32; 2],
    /// How many nodes were made: their paths' counter.
    made: usize,
    layers: usize,
    values: usize,
    stills: HashMap<String, Arc<Image>>,
    /// What each picture asset gave: it is decoded once.
    assets_read: HashMap<&'a str, Asset>,
    /// Its node in each composition's builder.
    stills_made: HashMap<(Uid, &'a str), Uid>,
    /// The pixels of the decoded pictures together.
    picture_pixels: u64,
    skipped: Vec<String>,
    /// The lines of `skipped`, each kept once.
    noted: HashSet<String>,
}

/// A picture asset, read.
#[derive(Clone)]
enum Asset {
    /// The key of its still, and what takes its own size to the stated one.
    Held { key: String, scale: [f64; 2] },
    /// Why none of its layers draws it.
    Refused(String),
}

/// One composition while it is lowered.
struct Stage<'a> {
    /// By `ind`, which parents and mattes name.
    by_ind: HashMap<i64, &'a Json>,
    /// The poses made so far, by `ind`.
    poses: HashMap<i64, Uid>,
}

/// A `ks` or a group's `tr`, as its numbers over time.
struct Pose {
    position: Vec<Anim>,
    anchor: Vec<Anim>,
    /// Percent.
    scale: Vec<Anim>,
    /// Degrees, clockwise.
    turn: Vec<Anim>,
    /// Degrees, and the axis' angle.
    skew: Vec<Anim>,
}

/// A skew by `angle` degrees along the axis at `axis`, as a turn, a scale along
/// x and y, and a turn before them (degrees): `R·S·R'`.
///
/// The shear `[1, k; 0, 1]` is a quarter turn, the scale `q ± k/2` with
/// `q = √(1 + k²/4)`, and a turn, by the closed form of a 2 × 2 matrix's
/// singular values.
fn skewed(angle: f64, axis: f64) -> [f64; 4] {
    let half = -angle.clamp(-89.9, 89.9).to_radians().tan() / 2.0;
    let q = (1.0 + half * half).sqrt();
    let lean = (-half).atan2(1.0).to_degrees();
    [
        (lean + 90.0) / 2.0 - axis,
        q + half,
        q - half,
        (lean - 90.0) / 2.0 + axis,
    ]
}

impl<'a> Lowering<'a> {
    fn note(&mut self, at: &str, what: impl std::fmt::Display) {
        let line = format!("{at}: {what}");
        if self.noted.insert(line.clone()) {
            self.skipped.push(line);
        }
    }

    fn node(&mut self, kind: NodeKind, inputs: &[(&str, Uid)], curves: Vec<ParamCurve>) -> Uid {
        let path = self.next_path();
        self.b.add(&path, kind, inputs, curves)
    }

    /// The next node's path.
    fn next_path(&mut self) -> String {
        self.made += 1;
        format!("n{}", self.made)
    }

    /// One more layer or shape item drawn, up to [`MAX_LAYERS`].
    fn count_drawn(&mut self) -> Result<(), PixlError> {
        self.layers += 1;
        if self.layers > MAX_LAYERS {
            return Err(PixlError::invalid(
                "source",
                format!("the animation draws over {MAX_LAYERS} layers and shape items"),
            ));
        }
        self.cancel.check("lottie import")
    }

    fn spend(&mut self, values: usize) -> Result<(), PixlError> {
        self.values = self.values.saturating_add(values);
        if self.values > MAX_VALUES {
            return Err(PixlError::invalid(
                "source",
                format!(
                    "the animation needs over {MAX_VALUES} curve keys, numbers and path references"
                ),
            ));
        }
        self.cancel.check("lottie import")
    }

    // ── Animated properties ──────────────────────────────────────────────────

    /// `f` of the numbers `of`, each of its `n` results over time: a constant
    /// when none of them moves, else a key on every frame.
    fn mix(
        &mut self,
        of: &[&Anim],
        n: usize,
        f: &dyn Fn(&[f64]) -> Vec<f64>,
    ) -> Result<Vec<Anim>, PixlError> {
        let at = |t: Time| f(&of.iter().map(|a| a.at(t)).collect::<Vec<f64>>());
        let ends = of
            .iter()
            .flat_map(|a| a.keys())
            .map(|k| self.clock.frame(k.at));
        let span = ends.fold(None, |s: Option<[f64; 2]>, v| {
            Some(s.map_or([v; 2], |[a, b]| [a.min(v), b.max(v)]))
        });
        let Some([from, to]) = span else {
            self.spend(n)?;
            return Ok(at(Time::ZERO)
                .into_iter()
                .map(|v| Anim(Curve::Constant(v)))
                .collect());
        };
        // Frame numbers are held to 1e8 when they are read.
        let (from, to) = (from.floor() as i64, to.ceil() as i64);
        self.spend((to - from + 1) as usize * n)?;
        let mut keys = vec![Vec::new(); n];
        for frame in from..=to {
            let t = self.clock.time(frame as f64);
            for (keys, value) in keys.iter_mut().zip(at(t)) {
                keys.push(Key {
                    at: t,
                    value,
                    interp: Interp::Linear,
                });
            }
        }
        Ok(keys.into_iter().map(|k| Anim(Curve::Keys(k))).collect())
    }

    /// The property `v` as its numbers over time, `or` where it states none.
    fn property(&mut self, v: Option<&Json>, or: &[f64], at: &str) -> Result<Vec<Anim>, PixlError> {
        let constant = |v: &[f64]| v.iter().map(|v| Anim(Curve::Constant(*v))).collect();
        let Some(v) = v else {
            return Ok(constant(or));
        };
        if v.get("x").is_some_and(Json::is_string) {
            self.note(
                at,
                "an expression is not evaluated: its property keeps its keys",
            );
        }
        let of = |v: &Json| numbers(v);
        let mut out = match v.get("k") {
            Some(k) => self.keyed(k, &of, at)?,
            None => None,
        }
        .unwrap_or_default();
        // What it does not state of a dimension stays as it was.
        let stated = out.len();
        out.extend(or.iter().skip(stated).map(|d| Anim(Curve::Constant(*d))));
        Ok(out)
    }

    /// The numbers `read` finds in a constant, or in each key's value, over
    /// time. `None` when it finds none.
    fn keyed(
        &mut self,
        k: &Json,
        read: &dyn Fn(&Json) -> Option<Vec<f64>>,
        at: &str,
    ) -> Result<Option<Vec<Anim>>, PixlError> {
        if let Some(v) = read(k) {
            self.spend(v.len())?;
            let fine = v.iter().all(|v| v.is_finite());
            return Ok(fine.then(|| v.into_iter().map(|v| Anim(Curve::Constant(v))).collect()));
        }
        // The keys: each one's time and value; the last may leave its value to
        // the `e` of the one before.
        let mut stops: Vec<(Time, Vec<f64>, &Json)> = Vec::new();
        let mut end: Option<Vec<f64>> = None;
        for key in k.as_array().map_or(&[][..], Vec::as_slice) {
            let Some(t) = number(key, "t") else {
                continue;
            };
            let value = key.get("s").and_then(read).or(end.take());
            end = key.get("e").and_then(read);
            let Some(value) = value.filter(|v| v.iter().all(|v| v.is_finite())) else {
                continue;
            };
            let t = self.clock.time(t);
            // Two keys at one time: the later holds from it.
            while stops.last().is_some_and(|(last, ..)| *last >= t) {
                stops.pop();
            }
            stops.push((t, value, key));
        }
        let Some((_, first, _)) = stops.first() else {
            return Ok(None);
        };
        let n = first.len();
        if stops.iter().any(|(_, v, _)| v.len() != n) {
            self.note(at, "keys of different lengths: the first is held");
            let held = first.iter().map(|v| Anim(Curve::Constant(*v)));
            return Ok(Some(held.collect()));
        }
        self.spend(stops.len() * n)?;
        let curve = |value: &dyn Fn(usize) -> f64, d: usize| {
            let keys = stops.iter().enumerate().map(|(i, (t, _, key))| Key {
                at: *t,
                value: value(i),
                interp: match stops.get(i + 1) {
                    Some((next, ..)) => {
                        let gap = [(*next - *t).to_f64(), value(i + 1) - value(i)];
                        easing(key, d, gap)
                    }
                    None => Interp::Step,
                },
            });
            Anim(Curve::Keys(keys.collect()))
        };
        // A motion path that bends: along it by its length, frame by frame.
        let bend = |key: &Json, name: &str| -> Option<Vec<f64>> {
            let v = key.get(name).and_then(numbers)?;
            (v.len() >= n && v.iter().any(|v| *v != 0.0)).then_some(v)
        };
        let bends = n >= 2
            && stops
                .iter()
                .any(|(_, _, key)| bend(key, "to").or(bend(key, "ti")).is_some());
        if !bends {
            return Ok(Some((0..n).map(|d| curve(&|i| stops[i].1[d], d)).collect()));
        }
        let progress = curve(&|i| i as f64, 0);
        let along = |of: &[f64]| {
            let i = (of[0].max(0.0) as usize).min(stops.len() - 1);
            let Some((_, to, _)) = stops.get(i + 1) else {
                return stops[i].1.clone();
            };
            let (_, from, key) = &stops[i];
            let none = vec![0.0; n];
            let out = bend(key, "to").unwrap_or(none.clone());
            let in_ = bend(key, "ti").unwrap_or(none);
            let point = |u: f64| -> Vec<f64> {
                let v = 1.0 - u;
                (0..n)
                    .map(|d| {
                        v * v * v * from[d]
                            + 3.0 * v * v * u * (from[d] + out[d])
                            + 3.0 * v * u * u * (to[d] + in_[d])
                            + u * u * u * to[d]
                    })
                    .collect()
            };
            by_length(&point, of[0] - i as f64)
        };
        self.mix(&[&progress], n, &along).map(Some)
    }

    // ── Compositions and layers ──────────────────────────────────────────────

    /// `layers` (the topmost first) on the canvas, cut to it.
    fn comp(&mut self, layers: &'a [Json], depth: usize) -> Result<Uid, PixlError> {
        let mut stage = Stage {
            by_ind: HashMap::new(),
            poses: HashMap::new(),
        };
        for l in layers {
            if let Some(ind) = whole(l, "ind") {
                stage.by_ind.entry(ind).or_insert(l);
            }
        }
        let mut top: Option<Uid> = None;
        for (i, layer) in layers.iter().enumerate().rev() {
            self.count_drawn()?;
            // A matte's source is drawn only as one.
            if set(layer, "td") {
                continue;
            }
            let name = layer_name(layer, i);
            let Some(picture) = self.layer(&mut stage, layer, &name, depth)? else {
                continue;
            };
            let mut mask = self.masks(&mut stage, layer, &name)?;
            if let Some(kind) = whole(layer, "tt").filter(|t| (1..=4).contains(t)) {
                let source = match whole(layer, "tp") {
                    Some(ind) => stage.by_ind.get(&ind).copied(),
                    None => i.checked_sub(1).map(|above| &layers[above]),
                };
                let plane = match source {
                    Some(s) => self.matte(&mut stage, s, kind, depth)?,
                    None => None,
                };
                mask = match (plane, mask) {
                    (Some(a), Some(b)) => Some(self.combine(a, b, MaskMode::Intersect)),
                    (None, _) => {
                        self.note(&name, "its matte is no layer drawn here: not applied");
                        mask
                    }
                    (plane, None) => plane,
                };
            }
            let blend = self.blend(layer, &name);
            let (opacity, curves) = self.shown(layer, &name)?;
            let mut inputs = vec![("over", picture)];
            inputs.extend(top.map(|u| ("under", u)));
            inputs.extend(mask.map(|m| ("mask", m)));
            top = Some(self.node(
                NodeKind::Composite(Composite { blend, opacity }),
                &inputs,
                curves,
            ));
        }
        let picture = match top {
            Some(t) => t,
            None => {
                let path = self.next_path();
                let canvas = (self.canvas[0], self.canvas[1]);
                super::document::blank(canvas, &path, &mut self.b)
            }
        };
        let rect = canvas_rect(self.canvas);
        Ok(self.node(
            NodeKind::Crop(Crop { rect }),
            &[("image", picture)],
            Vec::new(),
        ))
    }

    /// The layer's own picture on the canvas; `None` when it draws nothing.
    fn layer(
        &mut self,
        stage: &mut Stage<'a>,
        layer: &'a Json,
        name: &str,
        depth: usize,
    ) -> Result<Option<Uid>, PixlError> {
        if set(layer, "hd") {
            self.note(name, "hidden: left out");
            return Ok(None);
        }
        for (key, what) in [
            ("ef", "effects are not imported"),
            ("sy", "layer styles are not imported"),
        ] {
            if layer
                .get(key)
                .and_then(Json::as_array)
                .is_some_and(|a| !a.is_empty())
            {
                self.note(name, what);
            }
        }
        if set(layer, "ao") {
            self.note(name, "auto-orient along the motion path is not imported");
        }
        if set(layer, "ddd") {
            self.note(name, "a 3D layer is drawn flat");
        }
        match whole(layer, "ty") {
            Some(0) => self.precomp(stage, layer, name, depth),
            Some(1) => {
                let sides = [number(layer, "sw"), number(layer, "sh")].map(|v| v.unwrap_or(0.0));
                let rgb = layer.get("sc").and_then(Json::as_str).and_then(hex);
                let Some(rgb) = rgb else {
                    self.note(name, "a solid with no #rrggbb colour");
                    return Ok(None);
                };
                let pose = self.pose(stage, layer, name)?;
                let [w, h] = sides;
                let corners = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]];
                let knots: Vec<Anim> = corners
                    .iter()
                    .flat_map(|p| [*p; 3].concat())
                    .map(|v| Anim(Curve::Constant(v)))
                    .collect();
                let path = self.literal(&knots, true);
                let path = self.gather(&[path], Some(pose), PathMeeting::AsStated);
                let paint = VectorPaint::Solid(linear(&self.to_linear, rgb));
                Ok(Some(self.fill(path, paint, Vec::new())))
            }
            Some(2) => {
                let Some(picture) = self.picture(layer, name)? else {
                    return Ok(None);
                };
                let pose = self.pose(stage, layer, name)?;
                Ok(Some(self.place(picture, pose)))
            }
            Some(3) => Ok(None),
            Some(4) => {
                let pose = self.pose(stage, layer, name)?;
                let items = layer.get("shapes").and_then(Json::as_array);
                self.shapes(items.map_or(&[][..], Vec::as_slice), pose, name)
            }
            Some(5) => {
                let pose = self.pose(stage, layer, name)?;
                self.text(layer, pose, name)
            }
            other => {
                self.note(name, format!("a layer of type {other:?} is not imported"));
                Ok(None)
            }
        }
    }

    /// The layer and its parents, the outermost first.
    fn line(&mut self, stage: &Stage<'a>, layer: &'a Json, name: &str) -> Vec<&'a Json> {
        let mut line = vec![layer];
        while let Some(up) = line.last().and_then(|l| whole(l, "parent")) {
            let next = stage.by_ind.get(&up).copied();
            match next.filter(|_| line.len() <= MAX_PARENTS) {
                Some(n) => line.push(n),
                None => {
                    self.note(
                        name,
                        format!("its parent {up} is missing, or is over {MAX_PARENTS} up"),
                    );
                    break;
                }
            }
        }
        line.reverse();
        line
    }

    /// The layer's pose under its parents'.
    fn pose(
        &mut self,
        stage: &mut Stage<'a>,
        layer: &'a Json,
        name: &str,
    ) -> Result<Uid, PixlError> {
        let mut at = None;
        for l in self.line(stage, layer, name) {
            let ind = whole(l, "ind");
            let known = ind.and_then(|i| stage.poses.get(&i)).copied();
            let made = match known {
                Some(k) => k,
                None => self.transform(l.get("ks"), at, name)?,
            };
            if let Some(ind) = ind {
                stage.poses.insert(ind, made);
            }
            at = Some(made);
        }
        match at {
            Some(at) => Ok(at),
            None => self.transform(None, None, name),
        }
    }

    fn numbers_of(&mut self, ks: Option<&'a Json>, at: &str) -> Result<Pose, PixlError> {
        let get = |key: &str| ks.and_then(|k| k.get(key));
        let position = match get("p").filter(|p| set(p, "s")) {
            Some(p) => {
                let mut both = self.property(p.get("x"), &[0.0], at)?;
                both.truncate(1);
                both.extend(self.property(p.get("y"), &[0.0], at)?);
                both
            }
            None => self.property(get("p"), &[0.0; 2], at)?,
        };
        let mut skew = self.property(get("sk"), &[0.0], at)?;
        skew.truncate(1);
        skew.extend(self.property(get("sa"), &[0.0], at)?.into_iter().take(1));
        Ok(Pose {
            position,
            anchor: self.property(get("a"), &[0.0; 2], at)?,
            scale: self.property(get("s"), &[100.0; 2], at)?,
            turn: self.property(get("r").or(get("rz")), &[0.0], at)?,
            skew,
        })
    }

    /// The pose of one step of a shape's chain. The copy `nth` of a repeater
    /// is its transform taken `nth` and its offset times: so many times the
    /// movement and the turn, and the scale to that power, about the anchor.
    fn step(&mut self, step: Step<'a>, at: &str) -> Result<Pose, PixlError> {
        let (item, nth) = match step {
            Step::Group(tr) => return self.numbers_of(Some(tr), at),
            Step::Copy { item, nth } => (item, nth as f64),
        };
        let p = self.numbers_of(item.get("tr"), at)?;
        if p.skew[0].still() != Some(0.0) {
            self.note(at, "a repeater's skew is not imported");
        }
        let offset = self.property(item.get("o"), &[0.0], at)?.remove(0);
        let of = [
            &p.position[0],
            &p.position[1],
            &p.anchor[0],
            &p.anchor[1],
            &p.scale[0],
            &p.scale[1],
            &p.turn[0],
            &offset,
        ];
        let taken = move |v: &[f64]| {
            let times = nth + v[7];
            let power = |s: f64| 100.0 * (s / 100.0).abs().powf(times);
            // A mirrored copy of a mirrored one is not.
            let sign = |s: f64| {
                if s < 0.0 && times.rem_euclid(2.0) >= 1.0 {
                    -1.0
                } else {
                    1.0
                }
            };
            vec![
                v[0] * times + v[2],
                v[1] * times + v[3],
                v[2],
                v[3],
                sign(v[4]) * power(v[4]),
                sign(v[5]) * power(v[5]),
                v[6] * times,
            ]
        };
        let mut all = self.mix(&of, 7, &taken)?;
        let turn = all.split_off(6);
        let scale = all.split_off(4);
        let anchor = all.split_off(2);
        Ok(Pose {
            position: all,
            anchor,
            scale,
            turn,
            skew: vec![Anim::of(0.0), Anim::of(0.0)],
        })
    }

    /// How opaque one step of a shape's chain is, over time, in percent.
    fn step_opacity(&mut self, step: Step<'a>, at: &str) -> Result<Anim, PixlError> {
        let (item, nth) = match step {
            Step::Group(tr) => return Ok(self.property(tr.get("o"), &[100.0], at)?.remove(0)),
            Step::Copy { item, nth } => (item, nth as f64),
        };
        let tr = item.get("tr");
        let get = |key: &str| tr.and_then(|t| t.get(key));
        let first = self.property(get("so"), &[100.0], at)?.remove(0);
        let last = self.property(get("eo"), &[100.0], at)?.remove(0);
        let copies = self.property(item.get("c"), &[0.0], at)?.remove(0);
        let shown = move |v: &[f64]| {
            vec![if nth < v[2] {
                v[0] + (v[1] - v[0]) * nth / v[2]
            } else {
                0.0
            }]
        };
        Ok(self.mix(&[&first, &last, &copies], 1, &shown)?.remove(0))
    }

    /// One `ks`.
    fn transform(
        &mut self,
        ks: Option<&'a Json>,
        parent: Option<Uid>,
        at: &str,
    ) -> Result<Uid, PixlError> {
        let pose = self.numbers_of(ks, at)?;
        self.posed(&pose, parent)
    }

    /// `pose` under `parent`. A skew is a turn and a scale between two more
    /// transforms (`skewed`).
    fn posed(&mut self, pose: &Pose, parent: Option<Uid>) -> Result<Uid, PixlError> {
        let nothing = [Anim::of(0.0), Anim::of(0.0)];
        if pose.skew[0].still() == Some(0.0) {
            let moved = [&pose.position, &pose.anchor, &pose.scale].map(Vec::as_slice);
            return self.joint(moved, &pose.turn[0], parent);
        }
        let of = [&pose.turn[0], &pose.skew[0], &pose.skew[1]];
        let lean = |v: &[f64]| {
            let [out, sx, sy, in_] = skewed(v[1], v[2]);
            vec![v[0] + out, 100.0 * sx, 100.0 * sy, in_]
        };
        let lean = self.mix(&of, 4, &lean)?;
        let still = [Anim::of(100.0), Anim::of(100.0)];
        let outer = self.joint([&pose.position, &nothing, &lean[1..3]], &lean[0], parent)?;
        let inner = self.joint([&nothing, &nothing, &still], &lean[3], Some(outer))?;
        let own = [&nothing[..], &pose.anchor[..], &pose.scale[..]];
        self.joint(own, &Anim::of(0.0), Some(inner))
    }

    /// One `Transform3`: `moved` its position, anchor and scale in percent.
    fn joint(
        &mut self,
        moved: [&[Anim]; 3],
        turn: &Anim,
        parent: Option<Uid>,
    ) -> Result<Uid, PixlError> {
        let [position, anchor, scale] = moved;
        // A scale of nothing has no inverse to place a picture by.
        let mut held = [Anim::of(1.0), Anim::of(1.0)];
        for (held, stated) in held.iter_mut().zip(scale) {
            let stated = stated.scaled(0.01);
            *held = if stated.reaches_zero() {
                let off = |v: &[f64]| vec![if v[0].abs() < NOTHING { NOTHING } else { v[0] }];
                self.mix(&[&stated], 1, &off)?.remove(0)
            } else {
                stated
            };
        }
        let mut curves = Vec::new();
        let mut two = |of: &[Anim], path: &str, k: f64| {
            [0, 1].map(|i| of[i].scaled(k).on(&format!("/{path}/{i}"), &mut curves))
        };
        let [x, y] = two(position, "translate", 1.0);
        let [ax, ay] = two(anchor, "anchor", 1.0);
        let [sx, sy] = two(&held, "scale", 1.0);
        let turn = turn.on("/rotate/2", &mut curves);
        let inputs: Vec<(&str, Uid)> = parent.map(|p| ("parent", p)).into_iter().collect();
        Ok(self.node(
            NodeKind::Transform3(Transform3 {
                translate: [x, y, 0.0],
                rotate: [0.0, 0.0, turn],
                scale: [sx, sy, 1.0],
                anchor: [ax, ay, 0.0],
            }),
            &inputs,
            curves,
        ))
    }

    /// The layer's opacity, 0 outside its own time.
    fn shown(&mut self, layer: &Json, at: &str) -> Result<(f32, Vec<ParamCurve>), PixlError> {
        let stated = self.property(layer.get("ks").and_then(|k| k.get("o")), &[100.0], at)?;
        let held = |v: &[f64]| vec![(v[0] / 100.0).clamp(0.0, 1.0)];
        let opacity = self.mix(&[&stated[0]], 1, &held)?.remove(0);
        let (from, to) = (number(layer, "ip"), number(layer, "op"));
        let mut curves = Vec::new();
        let (Some(from), Some(to)) = (from, to) else {
            let v = opacity.on("/opacity", &mut curves);
            return Ok((v as f32, curves));
        };
        let (start, end) = (self.clock.time(from), self.clock.time(to));
        let step = |at: Time, value: f64| Key {
            at,
            value,
            interp: Interp::Step,
        };
        let mut keys = vec![step(self.clock.time(from - 1.0), 0.0)];
        if start < end {
            let inside = opacity.keys().iter().filter(|k| start < k.at && k.at < end);
            let mut first = step(start, opacity.at(start));
            if opacity.still().is_none() {
                first.interp = Interp::Linear;
            }
            keys.push(first);
            keys.extend(inside.cloned());
            if let Some(last) = keys.last_mut() {
                last.interp = Interp::Step;
            }
            keys.push(step(end, 0.0));
        }
        self.spend(keys.len())?;
        let v = Anim(Curve::Keys(keys)).on("/opacity", &mut curves);
        Ok((v as f32, curves))
    }

    fn blend(&mut self, layer: &Json, at: &str) -> Blend {
        const MODES: [BlendMode; 16] = [
            BlendMode::Normal,
            BlendMode::Multiply,
            BlendMode::Screen,
            BlendMode::Overlay,
            BlendMode::Darken,
            BlendMode::Lighten,
            BlendMode::ColourDodge,
            BlendMode::ColourBurn,
            BlendMode::HardLight,
            BlendMode::SoftLight,
            BlendMode::Difference,
            BlendMode::Exclusion,
            BlendMode::Hue,
            BlendMode::Saturation,
            BlendMode::Colour,
            BlendMode::Luminosity,
        ];
        let stated = whole(layer, "bm").unwrap_or(0);
        let mode = usize::try_from(stated).ok().and_then(|i| MODES.get(i));
        match mode {
            Some(BlendMode::Normal) => Blend::NORMAL,
            Some(mode) => Blend {
                mode: *mode,
                space: GradeSpace::Encoded {
                    space: ColourSpaceRef::Srgb,
                    intent: RenderingIntent::RelativeColorimetric,
                    black_point_compensation: false,
                },
            },
            None => {
                self.note(at, format!("blend mode {stated} is drawn as Normal"));
                Blend::NORMAL
            }
        }
    }

    // ── Mattes and masks ─────────────────────────────────────────────────────

    fn plane(&mut self, picture: Uid) -> Uid {
        self.node(
            NodeKind::AlphaToPlane(AlphaToPlane {}),
            &[("image", picture)],
            Vec::new(),
        )
    }

    fn combine(&mut self, base: Uid, layer: Uid, mode: MaskMode) -> Uid {
        self.node(
            NodeKind::PlaneCombine(PlaneCombine { mode }),
            &[("base", base), ("layer", layer)],
            Vec::new(),
        )
    }

    fn invert(&mut self, plane: Uid) -> Uid {
        self.node(
            NodeKind::PlaneInvert(PlaneInvert {}),
            &[("plane", plane)],
            Vec::new(),
        )
    }

    /// The layer `source` as a matte: its alpha (1), that inverted (2), its
    /// luminance (3), that inverted (4).
    fn matte(
        &mut self,
        stage: &mut Stage<'a>,
        source: &'a Json,
        kind: i64,
        depth: usize,
    ) -> Result<Option<Uid>, PixlError> {
        let name = layer_name(source, 0);
        let Some(picture) = self.layer(stage, source, &name, depth)? else {
            return Ok(None);
        };
        let mask = self.masks(stage, source, &name)?;
        let (opacity, curves) = self.shown(source, &name)?;
        let mut inputs = vec![("over", picture)];
        inputs.extend(mask.map(|m| ("mask", m)));
        let blend = Blend::NORMAL;
        let shown = self.node(
            NodeKind::Composite(Composite { blend, opacity }),
            &inputs,
            curves,
        );
        let plane = if kind <= 2 {
            self.plane(shown)
        } else {
            self.node(
                NodeKind::EncodedLumaToPlane(EncodedLumaToPlane {
                    weights: [0.2125, 0.7154, 0.0721],
                }),
                &[("image", shown)],
                Vec::new(),
            )
        };
        Ok(Some(if kind % 2 == 0 {
            self.invert(plane)
        } else {
            plane
        }))
    }

    /// The layer's masks, met in order.
    fn masks(
        &mut self,
        stage: &mut Stage<'a>,
        layer: &'a Json,
        name: &str,
    ) -> Result<Option<Uid>, PixlError> {
        let stated = layer.get("masksProperties").and_then(Json::as_array);
        let mut met: Option<Uid> = None;
        for m in stated.into_iter().flatten() {
            let mode = match m.get("mode").and_then(Json::as_str) {
                Some("n") => continue,
                Some("a") | None => MaskMode::Add,
                Some("s") => MaskMode::Subtract,
                Some("i") => MaskMode::Intersect,
                Some(other) => {
                    self.note(name, format!("a mask of mode {other:?} is not applied"));
                    continue;
                }
            };
            let Some(shape) = self.outline(m.get("pt"), name)? else {
                self.note(name, "a mask with no path is not applied");
                continue;
            };
            let grown = self.property(m.get("x"), &[0.0], name)?.remove(0);
            let shape = if grown.still() == Some(0.0) {
                shape
            } else {
                let mut curves = Vec::new();
                let distance = grown.on("/distance", &mut curves) as f32;
                self.node(
                    NodeKind::PathOffset(PathOffset {
                        distance,
                        join: LineJoin::Round,
                    }),
                    &[("geometry", shape)],
                    curves,
                )
            };
            let pose = self.pose(stage, layer, name)?;
            let path = self.gather(&[shape], Some(pose), PathMeeting::AsStated);
            let mut plane = {
                let white = self.fill(path, VectorPaint::Solid([1.0; 3]), Vec::new());
                self.plane(white)
            };
            plane = self.feathered(plane, m, stage, layer, name)?;
            if set(m, "inv") {
                plane = self.invert(plane);
            }
            let stated = self.property(m.get("o"), &[100.0], name)?;
            let held = |v: &[f64]| vec![(v[0] / 100.0).clamp(0.0, 1.0)];
            let opacity = self.mix(&[&stated[0]], 1, &held)?.remove(0);
            if opacity.still() != Some(1.0) {
                let mut curves = Vec::new();
                let opacity = opacity.on("/opacity", &mut curves) as f32;
                plane = self.node(
                    NodeKind::PlaneOpacity(PlaneOpacity { opacity }),
                    &[("plane", plane)],
                    curves,
                );
            }
            met = Some(match (met, mode) {
                (Some(base), _) => self.combine(base, plane, mode),
                // Nothing yet: a mask to take away takes it from everything.
                (None, MaskMode::Subtract) => self.invert(plane),
                (None, MaskMode::Add | MaskMode::Intersect) => plane,
            });
        }
        Ok(met)
    }

    /// `plane` softened by the feather of the mask `m`, which the layer's
    /// scales take to the canvas. The edge is a Gaussian whose four standard
    /// deviations are the feather.
    fn feathered(
        &mut self,
        plane: Uid,
        m: &'a Json,
        stage: &Stage<'a>,
        layer: &'a Json,
        name: &str,
    ) -> Result<Uid, PixlError> {
        let mut of = self.property(m.get("f"), &[0.0; 2], name)?;
        of.truncate(2);
        if of.iter().all(|f| f.still() == Some(0.0)) {
            return Ok(plane);
        }
        if of[0].still().is_none() || of[0].still() != of[1].still() {
            self.note(
                name,
                "a mask's feather that differs across and down is their mean",
            );
        }
        for l in self.line(stage, layer, name) {
            let scale = l.get("ks").and_then(|k| k.get("s"));
            of.extend(self.property(scale, &[100.0; 2], name)?.into_iter().take(2));
        }
        let sigma = |v: &[f64]| {
            let scale: f64 = v[2..].iter().map(|s| (s / 100.0).abs().sqrt()).product();
            vec![(v[0].max(0.0) + v[1].max(0.0)) / 8.0 * scale]
        };
        let sigma = self
            .mix(&of.iter().collect::<Vec<_>>(), 1, &sigma)?
            .remove(0);
        let mut curves = Vec::new();
        let sigma = sigma.on("/sigma", &mut curves) as f32;
        Ok(self.node(
            NodeKind::PlaneBlur(PlaneBlur { sigma }),
            &[("plane", plane)],
            curves,
        ))
    }

    // ── Pictures ─────────────────────────────────────────────────────────────

    fn place(&mut self, picture: Uid, pose: Uid) -> Uid {
        let resampler = self.resampler;
        self.node(
            NodeKind::Place(Place { resampler }),
            &[("image", picture), ("transform", pose)],
            Vec::new(),
        )
    }

    /// The picture of an image layer, the caller's before the file's own, at the
    /// size its asset states. Every layer of one asset shares one still.
    fn picture(&mut self, layer: &'a Json, name: &str) -> Result<Option<Uid>, PixlError> {
        let asset = layer
            .get("refId")
            .and_then(Json::as_str)
            .and_then(|id| self.assets.get_key_value(id).map(|(k, v)| (*k, *v)));
        let Some((id, asset)) = asset else {
            self.note(name, "its picture is not among the assets");
            return Ok(None);
        };
        let read = match self.assets_read.get(id) {
            Some(read) => read.clone(),
            None => {
                let read = self.read_picture(id, asset)?;
                self.assets_read.insert(id, read.clone());
                read
            }
        };
        let (key, scale) = match read {
            Asset::Held { key, scale } => (key, scale),
            Asset::Refused(why) => {
                self.note(name, why);
                return Ok(None);
            }
        };
        let here = (self.b.namespace(), id);
        if let Some(made) = self.stills_made.get(&here) {
            return Ok(Some(*made));
        }
        let still = self.node(NodeKind::Still(Still { key }), &[], Vec::new());
        let made = if scale == [1.0; 2] {
            still
        } else {
            let fit = self.node(
                NodeKind::Transform3(Transform3 {
                    translate: [0.0; 3],
                    rotate: [0.0; 3],
                    scale: [scale[0], scale[1], 1.0],
                    anchor: [0.0; 3],
                }),
                &[],
                Vec::new(),
            );
            self.place(still, fit)
        };
        self.stills_made.insert(here, made);
        Ok(Some(made))
    }

    /// Decode the asset `id` and hold it in `stills`; the pictures' pixels
    /// together count against `limits.max_pixels`.
    fn read_picture(&mut self, id: &str, asset: &Json) -> Result<Asset, PixlError> {
        let data = asset.get("p").and_then(Json::as_str).unwrap_or("");
        let embedded = data
            .strip_prefix("data:image/")
            .and_then(|rest| rest.split_once(";base64,"));
        let (format, bytes) = if let Some(p) = self.pictures.iter().find(|p| p.id == id) {
            (p.format, crate::read_source(p.source.clone())?.0)
        } else {
            let (format, data) = match embedded {
                Some(("png", data)) => (InputFormat::Png, data),
                Some(("jpeg" | "jpg", data)) => (InputFormat::Jpeg, data),
                Some(_) | None => {
                    return Ok(Asset::Refused(format!(
                        "its picture {id:?} is outside the file: give it in `pictures`"
                    )));
                }
            };
            match crate::svg_import::base64_decode(data) {
                Ok(bytes) => (format, bytes),
                Err(why) => {
                    return Ok(Asset::Refused(format!("its picture is damaged ({why})")));
                }
            }
        };
        let cap = Cap::new(self.limits, "limits");
        let mut image = match crate::decode::decode_capped(format, &bytes, 1, cap) {
            Ok(i) => i,
            Err(e @ PixlError::TooLarge { .. }) => return Err(e),
            Err(e) => return Ok(Asset::Refused(format!("its picture is refused ({e})"))),
        };
        let (w, h) = (u64::from(image.width), u64::from(image.height));
        self.picture_pixels = self.picture_pixels.saturating_add(w.saturating_mul(h));
        if let Some(l) = self.limits
            && self.picture_pixels > l.max_pixels
        {
            return Err(PixlError::TooLarge {
                field: "limits".into(),
                pixels: self.picture_pixels,
                limit: l.max_pixels,
                side: w.max(h),
                max_side: l.max_side,
            });
        }
        let stated = [number(asset, "w"), number(asset, "h")];
        let own = [image.width, image.height].map(f64::from);
        let colour = if image.meta.icc.is_some() || image.meta.cicp.is_some() {
            SourceColour::Embedded
        } else {
            SourceColour::Stated {
                space: ColourSpaceRef::Srgb,
            }
        };
        tag(&mut image, &colour, "colour")?;
        let key = still_key(self.b.namespace(), &self.next_path());
        self.stills.insert(key.clone(), Arc::new(image));
        let scale = [0, 1].map(|i| {
            let side = stated[i].filter(|v| *v > 0.0).unwrap_or(own[i]);
            side / own[i]
        });
        Ok(Asset::Held { key, scale })
    }

    fn precomp(
        &mut self,
        stage: &mut Stage<'a>,
        layer: &'a Json,
        name: &str,
        depth: usize,
    ) -> Result<Option<Uid>, PixlError> {
        let asset = layer
            .get("refId")
            .and_then(Json::as_str)
            .and_then(|id| self.assets.get(id).copied());
        let Some(inner) = asset.and_then(|a| a.get("layers")).and_then(Json::as_array) else {
            self.note(name, "its composition is not among the assets");
            return Ok(None);
        };
        if depth >= MAX_DEPTH {
            return Err(PixlError::invalid(
                "source",
                format!("compositions nest deeper than {MAX_DEPTH}, or one holds itself"),
            ));
        }
        let side = |key: &str, or: u32| {
            let stated = number(layer, key).filter(|v| (1.0..=1e6).contains(v));
            stated.map_or(or, |v| v.round() as u32)
        };
        let size = [side("w", self.canvas[0]), side("h", self.canvas[1])];
        Cap::new(self.limits, "limits").check(size[0].into(), size[1].into())?;
        self.made += 1;
        let ns = Uid::derive(self.b.namespace(), &format!("comp{}", self.made));
        let outer = std::mem::replace(&mut self.b, LowerBuilder::new(ns));
        let canvas = std::mem::replace(&mut self.canvas, size);
        let drawn = self.comp(inner, depth + 1);
        self.canvas = canvas;
        let made = std::mem::replace(&mut self.b, outer);
        let mut picture = self.node(
            NodeKind::Subgraph(Subgraph {
                graph: Box::new(made.finish(&[("picture", drawn?)])),
                output: "picture".into(),
            }),
            &[],
            Vec::new(),
        );
        // Its own frame 0 is at `st`, and it runs `sr` times as long.
        let stretch = number(layer, "sr").filter(|v| *v > 0.0).unwrap_or(1.0);
        let start = number(layer, "st").unwrap_or(0.0);
        if let Some(tm) = layer.get("tm") {
            // In the layer's own time, so its start and stretch are in the keys.
            let seconds = self.property(Some(tm), &[0.0], name)?.remove(0);
            let mut curves = Vec::new();
            let seconds = seconds.on("/seconds", &mut curves);
            picture = self.node(
                NodeKind::TimeRemap(TimeRemap { seconds }),
                &[("source", picture)],
                curves,
            );
        } else if start != 0.0 || stretch != 1.0 {
            picture = self.node(
                NodeKind::Retime(Retime {
                    offset: self.clock.time(-start / stretch),
                    speed: Speed::Constant(Rational::reduced(
                        1_000_000,
                        (stretch.min(1e6) * 1e6).round().max(1.0) as i128,
                    )),
                    clamp: None,
                }),
                &[("source", picture)],
                Vec::new(),
            );
        }
        let pose = self.pose(stage, layer, name)?;
        Ok(Some(self.place(picture, pose)))
    }

    // ── Shapes ───────────────────────────────────────────────────────────────

    /// A path of one subpath from its knots' numbers ([`KNOT`], six each).
    fn literal(&mut self, of: &[Anim], closed: bool) -> Uid {
        let mut curves = Vec::new();
        let knots = of
            .as_chunks::<6>()
            .0
            .iter()
            .enumerate()
            .map(|(k, n)| {
                let mut v = [0.0f32; 6];
                for ((v, n), leaf) in v.iter_mut().zip(n).zip(KNOT) {
                    *v = n.on(&format!("/path/subpaths/0/knots/{k}/{leaf}"), &mut curves) as f32;
                }
                Knot {
                    anchor: [v[0], v[1]],
                    in_ctrl: [v[2], v[3]],
                    out_ctrl: [v[4], v[5]],
                }
            })
            .collect();
        let path = VectorPath {
            subpaths: vec![Subpath {
                closed,
                knots,
                op: PathOp::Combine,
            }],
            fill_rule: FillRule::NonZero,
            inverted: false,
        };
        self.node(NodeKind::PathLiteral(PathLiteral { path }), &[], curves)
    }

    fn gather(&mut self, paths: &[Uid], pose: Option<Uid>, meeting: PathMeeting) -> Uid {
        let mut inputs: Vec<(&str, Uid)> = paths.iter().map(|p| ("paths", *p)).collect();
        inputs.extend(pose.map(|p| ("transform", p)));
        self.node(
            NodeKind::PathGroup(PathGroup { meeting }),
            &inputs,
            Vec::new(),
        )
    }

    fn fill(&mut self, path: Uid, paint: VectorPaint, curves: Vec<ParamCurve>) -> Uid {
        let canvas = self.canvas;
        self.node(
            NodeKind::VectorFill(VectorFill { canvas, paint }),
            &[("geometry", path)],
            curves,
        )
    }

    /// A Bézier shape property (`v`, and `i` and `o` as offsets from it).
    fn outline(&mut self, v: Option<&Json>, at: &str) -> Result<Option<Uid>, PixlError> {
        let Some(k) = v.and_then(|v| v.get("k")) else {
            return Ok(None);
        };
        let read = |v: &Json| {
            // A key holds its shape in an array of one.
            let v = v.get(0).unwrap_or(v);
            let list = |key: &str| v.get(key).and_then(Json::as_array);
            let (anchors, ins, outs) = (list("v")?, list("i")?, list("o")?);
            let mut out = Vec::with_capacity(anchors.len() * 6);
            for ((a, i), o) in anchors.iter().zip(ins).zip(outs) {
                let [a, i, o] = [numbers(a)?, numbers(i)?, numbers(o)?];
                let (a, i, o) = (a.get(..2)?, i.get(..2)?, o.get(..2)?);
                out.extend_from_slice(a);
                out.extend([a[0] + i[0], a[1] + i[1], a[0] + o[0], a[1] + o[1]]);
            }
            Some(out)
        };
        let first = k.get(0).and_then(|k| k.get("s")).and_then(|s| s.get(0));
        let closed = set(first.unwrap_or(k), "c");
        let numbers = self.keyed(k, &read, at)?;
        if numbers.as_ref().is_some_and(|n| n.len() / 6 > MAX_VERTICES) {
            return Err(PixlError::invalid(
                "source",
                format!("a path of over {MAX_VERTICES} vertices"),
            ));
        }
        Ok(numbers
            .filter(|n| n.len() >= 12)
            .map(|n| self.literal(&n, closed)))
    }

    /// The path of one shape item.
    fn path(&mut self, item: &'a Json, ty: &str, at: &str) -> Result<Option<Uid>, PixlError> {
        // Round a corner or a quarter: how far a handle reaches.
        const K: f64 = 0.552_284_749_830_793_6;
        if ty == "sh" {
            return self.outline(item.get("ks"), at);
        }
        let mut of = self.property(item.get("p"), &[0.0; 2], at)?;
        of.truncate(2);
        let corner = |p: [f64; 2]| [p[0], p[1], p[0], p[1], p[0], p[1]];
        let knots = match ty {
            "el" => {
                of.extend(self.property(item.get("s"), &[0.0; 2], at)?);
                let oval = |v: &[f64]| {
                    let (x, y, rx, ry) = (v[0], v[1], v[2] / 2.0, v[3] / 2.0);
                    [[0.0, -1.0], [1.0, 0.0], [0.0, 1.0], [-1.0, 0.0]]
                        .iter()
                        .flat_map(|[dx, dy]| {
                            let (ax, ay) = (x + dx * rx, y + dy * ry);
                            // Clockwise: the way on is (−dy, dx).
                            let (tx, ty) = (-dy * rx * K, dx * ry * K);
                            [ax, ay, ax - tx, ay - ty, ax + tx, ay + ty]
                        })
                        .collect::<Vec<f64>>()
                };
                self.mix(&of.iter().collect::<Vec<_>>(), 24, &oval)?
            }
            "rc" => {
                let size = self.property(item.get("s"), &[0.0; 2], at)?;
                of.extend(size.into_iter().take(2));
                of.extend(self.property(item.get("r"), &[0.0], at)?);
                let round = of[4].still() != Some(0.0);
                let bar = move |v: &[f64]| {
                    let (w, h) = (v[2] / 2.0, v[3] / 2.0);
                    let r = v[4].max(0.0).min(w.abs()).min(h.abs());
                    let mut out = Vec::with_capacity(48);
                    // From the top right corner, clockwise.
                    for [sx, sy] in [[1.0, -1.0], [1.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]] {
                        let (cx, cy): (f64, f64) = (v[0] + sx * w, v[1] + sy * h);
                        if !round {
                            out.extend(corner([cx, cy]));
                            continue;
                        }
                        // In along the way that ends here, out along the next.
                        let (a, b): ([f64; 2], [f64; 2]) = if sx * sy < 0.0 {
                            ([-sx, 0.0], [0.0, -sy])
                        } else {
                            ([0.0, -sy], [-sx, 0.0])
                        };
                        let on = |d: [f64; 2], by: f64| [cx + d[0] * by, cy + d[1] * by];
                        let (from, to) = (on(a, r), on(b, r));
                        let (c0, c1) = (on(a, r * (1.0 - K)), on(b, r * (1.0 - K)));
                        out.extend([from[0], from[1], from[0], from[1], c0[0], c0[1]]);
                        out.extend([to[0], to[1], c1[0], c1[1], to[0], to[1]]);
                    }
                    out
                };
                let n = if round { 48 } else { 24 };
                self.mix(&of.iter().collect::<Vec<_>>(), n, &bar)?
            }
            _ => {
                let star = whole(item, "sy") == Some(1);
                let count = self.property(item.get("pt"), &[5.0], at)?[0].still();
                let Some(count) = count.filter(|c| (3.0..=1000.0).contains(c)) else {
                    self.note(at, "a star whose number of points moves or is under 3");
                    return Ok(None);
                };
                for key in ["is", "os"] {
                    if self.property(item.get(key), &[0.0], at)?[0].still() != Some(0.0) {
                        self.note(at, "a star's roundness is not imported");
                    }
                }
                for key in ["or", "ir", "r"] {
                    of.extend(
                        self.property(item.get(key), &[0.0], at)?
                            .into_iter()
                            .take(1),
                    );
                }
                let n = count.round() as usize * if star { 2 } else { 1 };
                let burst = move |v: &[f64]| {
                    (0..n)
                        .flat_map(|i| {
                            let r = if star && i % 2 == 1 { v[3] } else { v[2] };
                            let turn = i as f64 / n as f64 * std::f64::consts::TAU;
                            let (s, c) = (turn + v[4].to_radians()).sin_cos();
                            corner([v[0] + r * s, v[1] - r * c])
                        })
                        .collect::<Vec<f64>>()
                };
                self.mix(&of.iter().collect::<Vec<_>>(), n * 6, &burst)?
            }
        };
        let knots = if whole(item, "d") == Some(3) {
            reversed(&knots)
        } else {
            knots
        };
        Ok(Some(self.literal(&knots, true)))
    }

    /// `path` cut by the trim item `tm`.
    fn trimmed(&mut self, path: Uid, tm: &'a Json, at: &str) -> Result<Uid, PixlError> {
        let mut of = self.property(tm.get("s"), &[0.0], at)?;
        of.truncate(1);
        of.extend(
            self.property(tm.get("e"), &[100.0], at)?
                .into_iter()
                .take(1),
        );
        of.extend(self.property(tm.get("o"), &[0.0], at)?.into_iter().take(1));
        // Where the part begins, and how much of the path it is.
        let part = |v: &[f64]| {
            let (s, e) = (v[0] / 100.0, v[1] / 100.0);
            let (from, long) = (s.min(e).clamp(0.0, 1.0), s.max(e).clamp(0.0, 1.0));
            ((from + v[2] / 360.0).rem_euclid(1.0), long - from)
        };
        let turns = of[2].still() != Some(0.0);
        // Up to the path's end, and past it round from the start.
        let up = |v: &[f64]| {
            let (from, long) = part(v);
            if long >= 1.0 {
                vec![0.0, 1.0]
            } else if turns {
                vec![from, (from + long).min(1.0)]
            } else {
                // Not turned: a part that begins at the very end stays there.
                let s = v[0].min(v[1]).clamp(0.0, 100.0) / 100.0;
                vec![s, (s + long).min(1.0)]
            }
        };
        let past = |v: &[f64]| {
            let (from, long) = part(v);
            let over = if long >= 1.0 { 0.0 } else { from + long - 1.0 };
            vec![0.0, over.clamp(0.0, 1.0)]
        };
        let refs: Vec<&Anim> = of.iter().collect();
        let mut pieces = Vec::new();
        #[allow(clippy::type_complexity)]
        let ways: [&dyn Fn(&[f64]) -> Vec<f64>; 2] = [&up, &past];
        for way in &ways[..if turns { 2 } else { 1 }] {
            let ends = self.mix(&refs, 2, way)?;
            let mut curves = Vec::new();
            let start = ends[0].on("/start", &mut curves) as f32;
            let end = ends[1].on("/end", &mut curves) as f32;
            pieces.push(self.node(
                NodeKind::TrimPath(TrimPath { start, end }),
                &[("path", path)],
                curves,
            ));
        }
        Ok(if let [one] = pieces[..] {
            one
        } else {
            self.gather(&pieces, None, PathMeeting::AsStated)
        })
    }

    /// Sort `items` (a group's, the topmost first) into `styles`, the lowest
    /// first, each with the paths above it.
    #[allow(clippy::too_many_arguments)]
    fn collect(
        &mut self,
        items: &'a [Json],
        chain: &[Step<'a>],
        styles: &mut Vec<Style<'a>>,
        mut active: Vec<usize>,
        mut trims: Vec<&'a Json>,
        at: &str,
    ) -> Result<(), PixlError> {
        // Checked before a step is added: the chain is the recursion's depth.
        let deeper = || match chain.len() < MAX_CHAIN {
            true => Ok(()),
            false => Err(PixlError::invalid(
                "source",
                format!("a shape stands under over {MAX_CHAIN} groups and repeaters"),
            )),
        };
        for (i, item) in items.iter().enumerate().rev() {
            if set(item, "hd") {
                continue;
            }
            self.count_drawn()?;
            let ty = item.get("ty").and_then(Json::as_str).unwrap_or("");
            match ty {
                "tr" => {}
                "fl" | "gf" | "st" | "gs" => {
                    active.push(styles.len());
                    styles.push(Style {
                        item,
                        is_stroke: matches!(ty, "st" | "gs"),
                        chain: chain.to_vec(),
                        paths: Vec::new(),
                    });
                }
                "gr" => {
                    let inner = item.get("it").and_then(Json::as_array);
                    let inner = inner.map_or(&[][..], Vec::as_slice);
                    let is_tr = |i: &&Json| i.get("ty").and_then(Json::as_str) == Some("tr");
                    deeper()?;
                    let mut under = chain.to_vec();
                    under.extend(inner.iter().find(is_tr).map(Step::Group));
                    self.spend(active.len())?;
                    self.collect(inner, &under, styles, active.clone(), trims.clone(), at)?;
                }
                "sh" | "rc" | "el" | "sr" => {
                    let Some(mut path) = self.path(item, ty, at)? else {
                        continue;
                    };
                    for tm in trims.iter().rev() {
                        path = self.trimmed(path, tm, at)?;
                    }
                    for s in &active {
                        // From this path's group up to the style's.
                        let between = &chain[styles[*s].chain.len()..];
                        self.spend(1 + between.len())?;
                        let own = match self.chained(between, None, at)? {
                            Some(m) => self.gather(&[path], Some(m), PathMeeting::AsStated),
                            None => path,
                        };
                        styles[*s].paths.push(own);
                    }
                }
                "tm" => {
                    if whole(item, "m") == Some(2) {
                        self.note(at, "paths trimmed one after another are trimmed each alone");
                    }
                    trims.push(item);
                }
                // Everything above it, once for each copy.
                "rp" => {
                    let copies = self.property(item.get("c"), &[0.0], at)?.remove(0);
                    let keyed = copies.keys().iter().map(|k| k.value);
                    let most = keyed.fold(copies.at(Time::ZERO), f64::max).ceil();
                    if most > MAX_COPIES {
                        return Err(PixlError::invalid(
                            "source",
                            format!("a repeater makes over {MAX_COPIES} copies"),
                        ));
                    }
                    if copies.still().is_none() && !active.is_empty() {
                        self.note(
                            at,
                            "copies that come and go are all drawn by a style below their repeater",
                        );
                    }
                    // The lowest first: the last copy, where each goes below.
                    let most = most.max(0.0) as usize;
                    let below = whole(item, "m") == Some(2);
                    for n in 0..most {
                        let nth = if below { most - 1 - n } else { n };
                        deeper()?;
                        self.spend(active.len())?;
                        let mut under = chain.to_vec();
                        under.push(Step::Copy { item, nth });
                        self.collect(
                            &items[..i],
                            &under,
                            styles,
                            active.clone(),
                            trims.clone(),
                            at,
                        )?;
                    }
                    return Ok(());
                }
                "mm" if whole(item, "mm") == Some(1) => {}
                other => self.note(at, format!("a shape item {other:?} is not imported")),
            }
        }
        Ok(())
    }

    /// The transforms `chain` (outermost first) under `parent`.
    fn chained(
        &mut self,
        chain: &[Step<'a>],
        parent: Option<Uid>,
        at: &str,
    ) -> Result<Option<Uid>, PixlError> {
        let mut top = parent;
        for step in chain {
            let pose = self.step(*step, at)?;
            top = Some(self.posed(&pose, top)?);
        }
        Ok(top)
    }

    /// A shape layer's picture.
    fn shapes(&mut self, items: &'a [Json], pose: Uid, at: &str) -> Result<Option<Uid>, PixlError> {
        let mut styles = Vec::new();
        self.collect(items, &[], &mut styles, Vec::new(), Vec::new(), at)?;
        let mut top: Option<Uid> = None;
        for style in styles.iter().filter(|s| !s.paths.is_empty()) {
            let whole_pose = self.chained(&style.chain, Some(pose), at)?;
            let path = if style.is_stroke {
                let path = self.gather(&style.paths, None, PathMeeting::AsStated);
                let outlined = self.stroked(path, style.item, at)?;
                self.gather(&[outlined], whole_pose, PathMeeting::AsStated)
            } else {
                let rule = match whole(style.item, "r") {
                    Some(2) => FillRule::EvenOdd,
                    _ => FillRule::NonZero,
                };
                self.gather(&style.paths, whole_pose, PathMeeting::Joined { rule })
            };
            let Some(paint) = self.paint(style, whole_pose, at)? else {
                continue;
            };
            let (over, mask) = match paint {
                Paint::Colour(rgb, curves) => {
                    (self.fill(path, VectorPaint::Solid(rgb), curves), None)
                }
                Paint::Ramp(ramp) => {
                    let white = self.fill(path, VectorPaint::Solid([1.0; 3]), Vec::new());
                    (ramp, Some(self.plane(white)))
                }
            };
            // The style's opacity times its groups'.
            let mut of = self.property(style.item.get("o"), &[100.0], at)?;
            of.truncate(1);
            for tr in &style.chain {
                of.push(self.step_opacity(*tr, at)?);
            }
            let product = |v: &[f64]| {
                let all: f64 = v.iter().map(|v| (v / 100.0).clamp(0.0, 1.0)).product();
                vec![all]
            };
            let opacity = self
                .mix(&of.iter().collect::<Vec<_>>(), 1, &product)?
                .remove(0);
            let mut curves = Vec::new();
            let opacity = opacity.on("/opacity", &mut curves) as f32;
            let blend = self.blend(style.item, at);
            let mut inputs = vec![("over", over)];
            inputs.extend(mask.map(|m| ("mask", m)));
            inputs.extend(top.map(|u| ("under", u)));
            top = Some(self.node(
                NodeKind::Composite(Composite { blend, opacity }),
                &inputs,
                curves,
            ));
        }
        Ok(top)
    }

    /// `path` as the outline of the stroke item.
    fn stroked(&mut self, path: Uid, item: &'a Json, at: &str) -> Result<Uid, PixlError> {
        let stated = self.property(item.get("w"), &[1.0], at)?;
        let held = |v: &[f64]| vec![v[0].clamp(1e-3, 1e6)];
        let width = self.mix(&[&stated[0]], 1, &held)?.remove(0);
        // Dashes are in widths here, so in the file's units only of a still one.
        let (mut dashes, mut dash_offset) = (Vec::new(), 0.0f32);
        for d in item.get("d").and_then(Json::as_array).into_iter().flatten() {
            let v = self.property(d.get("v"), &[0.0], at)?[0].still();
            let (Some(v), Some(w)) = (v, width.still()) else {
                self.note(
                    at,
                    "a dash that moves, or of a stroke whose width does, is solid",
                );
                dashes.clear();
                break;
            };
            match d.get("n").and_then(Json::as_str) {
                Some("o") => dash_offset = (v / w).clamp(-1e6, 1e6) as f32,
                _ => dashes.push((v / w).clamp(0.0, 1e4) as f32),
            }
        }
        dashes.truncate(32);
        if dashes.iter().sum::<f32>() < 0.01 {
            dashes.clear();
        }
        let mut curves = Vec::new();
        let stroke = VectorStroke {
            width: width.on("/stroke/width", &mut curves) as f32,
            paint: VectorPaint::Solid([1.0; 3]),
            opacity: 1.0,
            align: StrokeAlign::Centre,
            cap: match whole(item, "lc") {
                Some(1) => LineCap::Butt,
                Some(3) => LineCap::Square,
                _ => LineCap::Round,
            },
            join: match whole(item, "lj") {
                Some(1) => LineJoin::Miter,
                Some(3) => LineJoin::Bevel,
                _ => LineJoin::Round,
            },
            miter_limit: number(item, "ml").unwrap_or(4.0).clamp(1.0, 500.0) as f32,
            dashes,
            dash_offset,
            width_profile: None,
        };
        Ok(self.node(
            NodeKind::PathOutlineStroke(PathOutlineStroke { stroke }),
            &[("geometry", path)],
            curves,
        ))
    }

    /// What a style paints with; a gradient moves with `pose`, as its shape does.
    fn paint(
        &mut self,
        style: &Style<'a>,
        pose: Option<Uid>,
        at: &str,
    ) -> Result<Option<Paint>, PixlError> {
        let item = style.item;
        let moved = self.to_linear.clone();
        if let Some(c) = item.get("c") {
            let mut stated = self.property(Some(c), &[0.0; 3], at)?;
            stated.truncate(3);
            let light = move |v: &[f64]| light(&moved, [v[0], v[1], v[2]]).to_vec();
            let of = self.mix(&stated.iter().collect::<Vec<_>>(), 3, &light)?;
            let mut curves = Vec::new();
            let rgb = [0, 1, 2].map(|i| of[i].on(&format!("/paint/Solid/{i}"), &mut curves) as f32);
            return Ok(Some(Paint::Colour(rgb, curves)));
        }
        let count = item
            .get("g")
            .and_then(|g| whole(g, "p"))
            .and_then(|p| usize::try_from(p).ok())
            .unwrap_or(0);
        let ramp = self.property(item.get("g").and_then(|g| g.get("k")), &[], at)?;
        if count == 0 || ramp.len() < count.saturating_mul(4) {
            self.note(at, "a gradient with no stops");
            return Ok(None);
        }
        let mut curves = Vec::new();
        let stated = count + (ramp.len() - 4 * count) / 2;
        if stated > MAX_STOPS {
            return Err(PixlError::invalid(
                "source",
                format!("a gradient of over {MAX_STOPS} stops"),
            ));
        }
        // Position, colour and alpha of each stop.
        let made = ramp_length(stated);
        let read = move |v: &[f64]| ramp_stops(v.split_at(4 * count), &|rgb| light(&moved, rgb));
        let numbers = self.mix(&ramp.iter().collect::<Vec<_>>(), 5 * made, &read)?;
        let stops = numbers.as_chunks::<5>().0.iter().enumerate().map(|(i, s)| {
            let mut leaf =
                |k: usize, name: &str| s[k].on(&format!("/stops/{i}/{name}"), &mut curves) as f32;
            RampStop {
                position: leaf(0, "position"),
                colour: [
                    leaf(1, "colour/0"),
                    leaf(2, "colour/1"),
                    leaf(3, "colour/2"),
                ],
                alpha: leaf(4, "alpha"),
            }
        });
        let stops = stops.collect();
        let mut ends = self.property(item.get("s"), &[0.0; 2], at)?;
        ends.truncate(2);
        ends.extend(
            self.property(item.get("e"), &[0.0; 2], at)?
                .into_iter()
                .take(2),
        );
        let shape = if whole(item, "t") == Some(2) {
            // The focus is so much of the radius out, along the ramp turned.
            ends.extend(
                self.property(item.get("h"), &[0.0], at)?
                    .into_iter()
                    .take(1),
            );
            ends.extend(
                self.property(item.get("a"), &[0.0], at)?
                    .into_iter()
                    .take(1),
            );
            let round = |v: &[f64]| {
                let out = [v[2] - v[0], v[3] - v[1]];
                let radius = out[0].hypot(out[1]).max(1e-3);
                let far = radius * (v[4] / 100.0).clamp(-0.99, 0.99);
                let (s, c) = (out[1].atan2(out[0]) + v[5].to_radians()).sin_cos();
                vec![v[0], v[1], radius, v[0] + far * c, v[1] + far * s]
            };
            let of = self.mix(&ends.iter().collect::<Vec<_>>(), 5, &round)?;
            let mut leaf = |k: usize, name: &str| {
                of[k].on(&format!("/shape/Radial/{name}"), &mut curves) as f32
            };
            RampShape::Radial {
                centre: [leaf(0, "centre/0"), leaf(1, "centre/1")],
                radius: leaf(2, "radius"),
                focus: [leaf(3, "focus/0"), leaf(4, "focus/1")],
                focus_radius: 0.0,
            }
        } else {
            let mut leaf = |k: usize, name: &str| {
                ends[k].on(&format!("/shape/Linear/{name}"), &mut curves) as f32
            };
            RampShape::Linear {
                from: [leaf(0, "from/0"), leaf(1, "from/1")],
                to: [leaf(2, "to/0"), leaf(3, "to/1")],
            }
        };
        let canvas = self.canvas;
        let inputs: Vec<(&str, Uid)> = pose.map(|p| ("transform", p)).into_iter().collect();
        Ok(Some(Paint::Ramp(self.node(
            NodeKind::RampFill(RampFill {
                canvas,
                to_ramp: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
                shape,
                spread: RampSpread::Pad,
                stops,
            }),
            &inputs,
            curves,
        ))))
    }

    // ── Text ─────────────────────────────────────────────────────────────────

    /// A text layer's picture: each of its documents over the time it stands.
    fn text(&mut self, layer: &'a Json, pose: Uid, at: &str) -> Result<Option<Uid>, PixlError> {
        let t = layer.get("t");
        let get = |key: &str| t.and_then(|t| t.get(key));
        if get("a")
            .and_then(Json::as_array)
            .is_some_and(|a| !a.is_empty())
        {
            self.note(at, "text animators are not imported: the text stands still");
        }
        if get("p")
            .and_then(Json::as_object)
            .is_some_and(|p| p.contains_key("m"))
        {
            self.note(at, "a text on a mask's path is set on a level line");
        }
        let documents = get("d").and_then(|d| d.get("k")).and_then(Json::as_array);
        let documents = documents.map_or(&[][..], Vec::as_slice);
        let mut top: Option<Uid> = None;
        for (i, d) in documents.iter().enumerate() {
            self.count_drawn()?;
            let Some(words) = d.get("s") else {
                continue;
            };
            let next = documents.get(i + 1).and_then(|n| number(n, "t"));
            let from = self.clock.time(number(d, "t").unwrap_or(0.0));
            let until = next.map(|t| self.clock.time(t));
            // The first stands before its own time too.
            let mut keys = Vec::new();
            let mut step = |at: Time, value: f64| {
                keys.push(Key {
                    at,
                    value,
                    interp: Interp::Step,
                });
            };
            if i > 0 {
                step(self.clock.time(number(d, "t").unwrap_or(0.0) - 1.0), 0.0);
            }
            if until.is_some_and(|u| u <= from) {
                continue;
            }
            step(from, 1.0);
            if let Some(until) = until {
                step(until, 0.0);
            }
            let shown = if keys.len() == 1 {
                Anim::of(1.0)
            } else {
                Anim(Curve::Keys(keys))
            };
            top = self.words(words, pose, &shown, top, at)?;
        }
        Ok(top)
    }

    /// One text document over `under`, as opaque as `shown`.
    fn words(
        &mut self,
        s: &'a Json,
        pose: Uid,
        shown: &Anim,
        under: Option<Uid>,
        at: &str,
    ) -> Result<Option<Uid>, PixlError> {
        let text = s.get("t").and_then(Json::as_str).unwrap_or("");
        let text: String = text.replace("\r\n", "\n").replace(['\r', '\u{3}'], "\n");
        let text = match whole(s, "ca") {
            Some(1) => text.to_uppercase(),
            Some(2) => {
                self.note(at, "small capitals are set as written");
                text
            }
            _ => text,
        };
        let name = s.get("f").and_then(Json::as_str).unwrap_or("");
        let fonts = self.fonts;
        let Some(row) = fonts.rows.iter().find(|r| r.name == name) else {
            let why = format!("its font {name:?} has no row in the font table");
            return match fonts.unknown {
                UnknownFamily::Refuse => Err(PixlError::invalid(
                    "fonts.rows",
                    format!("{at}: {why}: add one, or state UnknownFamily::ListInSkipped"),
                )),
                UnknownFamily::ListInSkipped => {
                    self.note(at, format!("{why}: the text is not set"));
                    Ok(under)
                }
            };
        };
        let size = number(s, "s").unwrap_or(0.0);
        if size <= 0.0 || text.trim().is_empty() {
            return Ok(under);
        }
        let tall = number(s, "lh").filter(|v| *v > 0.0).unwrap_or(1.2 * size);
        let raised = number(s, "ls").unwrap_or(0.0);
        let spacing = number(s, "tr").unwrap_or(0.0) / 1000.0 * size;
        let span = |text: &str| {
            let mut span = plain_span(text, size as f32, (&row.font, &row.fallback_fonts));
            span.letter_spacing = spacing as f32;
            span
        };
        let height = LineHeight::Pixels(tall as f32);
        let justify = |last_line: LastLine| Alignment::Justify {
            last_line,
            gaps: JustifyGaps::Spaces,
        };
        let side = whole(s, "j");
        let pair = |key: &str| {
            let v = s.get(key).and_then(numbers)?;
            Some([*v.first()?, *v.get(1)?]).filter(|v| v.iter().all(|v| v.is_finite()))
        };
        let mut lines = Vec::new();
        if let Some([w, h]) = pair("sz").filter(|v| v[0] > 0.0 && v[1] > 0.0) {
            let align = match side {
                Some(1) => Alignment::End,
                Some(2) => Alignment::Centre,
                Some(3) => justify(LastLine::Start),
                Some(4) => justify(LastLine::End),
                Some(5) => justify(LastLine::Centre),
                _ => Alignment::Start,
            };
            let [x, y] = pair("ps").unwrap_or([0.0; 2]);
            let frame = Frame::Box {
                origin: [x as f32, (y - raised) as f32],
                width: w as f32,
                height: BoxHeight::Fixed(h as f32),
            };
            let path = self.next_path();
            let set = (frame, align, None);
            lines.push(text_outline(
                vec![span(&text)],
                set,
                height,
                &path,
                &mut self.b,
            ));
        } else {
            let align = match side {
                Some(1 | 4) => Alignment::End,
                Some(2 | 5) => Alignment::Centre,
                _ => Alignment::Start,
            };
            for (i, line) in text.split('\n').enumerate() {
                if line.trim().is_empty() {
                    continue;
                }
                // Its baseline: a level path long enough either way.
                let long = (2.0 * size + spacing.abs()) * (line.chars().count() + 1) as f64;
                let y = i as f64 * tall - raised;
                let ends = [-long, long].map(|x| [[x, y]; 3].concat()).concat();
                let ends: Vec<Anim> = ends.into_iter().map(Anim::of).collect();
                let base = self.literal(&ends, false);
                let frame = Frame::Path {
                    start_offset: long as f32,
                };
                let path = self.next_path();
                let set = (frame, align, Some(base));
                lines.push(text_outline(
                    vec![span(line)],
                    set,
                    height,
                    &path,
                    &mut self.b,
                ));
            }
        }
        let letters = self.gather(&lines, None, PathMeeting::AsStated);
        let colour = |key: &str| {
            let v = s.get(key).and_then(numbers).filter(|v| v.len() >= 3)?;
            Some(light(&self.to_linear, [v[0], v[1], v[2]]).map(|v| v as f32))
        };
        let (fill, edge) = (colour("fc"), colour("sc"));
        let width = number(s, "sw").filter(|w| *w > 0.0);
        let mut parts = Vec::new();
        if let Some(rgb) = fill {
            parts.push((letters, rgb));
        }
        if let (Some(rgb), Some(width)) = (edge, width) {
            let stroke = VectorStroke {
                width: width as f32,
                paint: VectorPaint::Solid([1.0; 3]),
                opacity: 1.0,
                align: StrokeAlign::Centre,
                cap: LineCap::Round,
                join: LineJoin::Round,
                miter_limit: 4.0,
                dashes: Vec::new(),
                dash_offset: 0.0,
                width_profile: None,
            };
            let outline = self.node(
                NodeKind::PathOutlineStroke(PathOutlineStroke { stroke }),
                &[("geometry", letters)],
                Vec::new(),
            );
            // Under the letters' fill unless the document says over it.
            let at = if set(s, "of") { parts.len() } else { 0 };
            parts.insert(at, (outline, rgb));
        }
        let mut top = under;
        for (path, rgb) in parts {
            let path = self.gather(&[path], Some(pose), PathMeeting::AsStated);
            let over = self.fill(path, VectorPaint::Solid(rgb), Vec::new());
            let mut curves = Vec::new();
            let opacity = shown.on("/opacity", &mut curves) as f32;
            let mut inputs = vec![("over", over)];
            inputs.extend(top.map(|u| ("under", u)));
            top = Some(self.node(
                NodeKind::Composite(Composite {
                    blend: Blend::NORMAL,
                    opacity,
                }),
                &inputs,
                curves,
            ));
        }
        Ok(top)
    }
}

/// The knots the other way round from the same first one, each one's handles
/// swapped: the shape direction 3.
fn reversed(knots: &[Anim]) -> Vec<Anim> {
    let each: Vec<&[Anim; 6]> = knots.as_chunks::<6>().0.iter().collect();
    (0..each.len())
        .map(|i| each[(each.len() - i) % each.len()])
        .flat_map(|k| [&k[..2], &k[4..6], &k[2..4]].concat())
        .collect()
}

/// How many stops [`ramp_stops`] makes of `stated`.
fn ramp_length(stated: usize) -> usize {
    match stated {
        1 => 1,
        n => (n - 1) * (RAMP_CUTS + 1),
    }
}

/// The straight pieces a stretch between two stops is cut into: the file mixes
/// on sRGB codes and a ramp in linear light.
const RAMP_CUTS: usize = 16;

/// A gradient's colour stops (position, red, green, blue) and its alpha stops
/// (position, alpha) as one ramp's: each stop's position, linear colour and
/// alpha.
fn ramp_stops(
    (colours, alphas): (&[f64], &[f64]),
    light: &dyn Fn([f64; 3]) -> [f64; 3],
) -> Vec<f64> {
    // The rows in order, a position before the last one's being that one's.
    let rows = |of: &[f64], n: usize| -> Vec<(f64, Vec<f64>)> {
        let mut last = 0.0f64;
        of.chunks_exact(n)
            .map(|r| {
                last = r[0].clamp(0.0, 1.0).max(last);
                (last, r[1..].to_vec())
            })
            .collect()
    };
    // The value at `t`: past a hard edge there, or up to it.
    let at = |rows: &[(f64, Vec<f64>)], t: f64, past: bool| -> Vec<f64> {
        let next = rows.partition_point(|(p, _)| *p < t || (past && *p == t));
        match (next.checked_sub(1).map(|i| &rows[i]), rows.get(next)) {
            (Some((p, a)), Some((q, b))) => {
                let u = (t - p) / (q - p);
                a.iter().zip(b).map(|(a, b)| a + u * (b - a)).collect()
            }
            (Some((_, end)), None) | (None, Some((_, end))) => end.clone(),
            (None, None) => vec![1.0],
        }
    };
    let (colours, alphas) = (rows(colours, 4), rows(alphas, 2));
    let mut places: Vec<f64> = colours.iter().chain(&alphas).map(|(p, _)| *p).collect();
    places.sort_by(f64::total_cmp);
    let mut out = Vec::new();
    let mut stop = |t: f64, rgb: &[f64], alpha: f64| {
        let rgb = light([rgb[0], rgb[1], rgb[2]]);
        out.extend([t, rgb[0], rgb[1], rgb[2], alpha.clamp(0.0, 1.0)]);
    };
    if let [only] = places[..] {
        stop(only, &at(&colours, only, true), at(&alphas, only, true)[0]);
    }
    for &[from, to] in places.array_windows() {
        let [a, b] = [&colours, &alphas].map(|r| (at(r, from, true), at(r, to, false)));
        for k in 0..=RAMP_CUTS {
            let u = k as f64 / RAMP_CUTS as f64;
            let mix = |(a, b): &(Vec<f64>, Vec<f64>)| -> Vec<f64> {
                a.iter().zip(b).map(|(a, b)| a + u * (b - a)).collect()
            };
            stop(from + u * (to - from), &mix(&a), mix(&b)[0]);
        }
    }
    out
}

/// A layer's name for a note.
fn layer_name(layer: &Json, index: usize) -> String {
    match layer.get("nm").and_then(Json::as_str) {
        Some(n) => format!("layer {n:?}"),
        None => format!("layer {}", whole(layer, "ind").unwrap_or(index as i64)),
    }
}

/// How the segment leaving `key` runs in dimension `d`; `gap` is its length in
/// seconds and in value, which the file's handles are fractions of.
fn easing(key: &Json, d: usize, gap: [f64; 2]) -> Interp {
    if set(key, "h") {
        return Interp::Step;
    }
    let handle = |name: &str| -> Option<[f64; 2]> {
        let h = key.get(name)?;
        let part = |axis: &str| {
            let v = numbers(h.get(axis)?)?;
            v.get(d).or(v.first()).copied().filter(|v| v.is_finite())
        };
        Some([part("x")?.clamp(0.0, 1.0), part("y")?])
    };
    match (handle("o"), handle("i")) {
        (Some(o), Some(i)) => Interp::Bezier {
            out: [o[0] * gap[0], o[1] * gap[1]],
            in_: [(i[0] - 1.0) * gap[0], (i[1] - 1.0) * gap[1]],
        },
        _ => Interp::Linear,
    }
}

/// The point `part` of the way along the curve `point` (over `0..=1`) by its
/// length, measured in 64 chords.
fn by_length(point: &dyn Fn(f64) -> Vec<f64>, part: f64) -> Vec<f64> {
    const CHORDS: usize = 64;
    let points: Vec<Vec<f64>> = (0..=CHORDS)
        .map(|i| point(i as f64 / CHORDS as f64))
        .collect();
    let chord = |i: usize| {
        let of = points[i].iter().zip(&points[i + 1]);
        of.map(|(a, b)| (b - a) * (b - a)).sum::<f64>().sqrt()
    };
    let mut left = (0..CHORDS).map(chord).sum::<f64>() * part;
    for i in 0..CHORDS {
        let long = chord(i);
        // An easing may run past an end: on along the last chord there.
        if left <= long || i == CHORDS - 1 {
            let t = if long > 0.0 { left / long } else { 0.0 };
            let of = points[i].iter().zip(&points[i + 1]);
            return of.map(|(a, b)| a + (b - a) * t).collect();
        }
        left -= long;
    }
    point(1.0)
}

/// sRGB codes to linear PixlRGB.
fn light(to: &SpaceMove, rgb: [f64; 3]) -> [f64; 3] {
    linear(to, rgb.map(|v| v as f32)).map(f64::from)
}

/// sRGB codes to linear PixlRGB.
fn linear(to: &SpaceMove, rgb: [f32; 3]) -> [f32; 3] {
    let mut out = rgb.to_vec();
    match to.apply(&mut out, 1) {
        Ok(()) => [out[0], out[1], out[2]],
        Err(_) => rgb,
    }
}

/// `#rrggbb`, its codes over 255.
fn hex(text: &str) -> Option<[f32; 3]> {
    let digits = text.strip_prefix('#').filter(|d| d.len() == 6)?;
    let v = u32::from_str_radix(digits, 16).ok()?;
    Some([16, 8, 0].map(|s| ((v >> s) & 255) as f32 / 255.0))
}
