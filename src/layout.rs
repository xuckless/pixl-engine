//! Layout: placing the pictures of a graph by a stated tree of frames.
//!
//! [`layout`] solves a [`LayoutNode`] tree into absolute canvas rectangles
//! and [`layout_edits`] turns the result into [`Edit`]s on the graph: a
//! leaf names the `Place` node that places a layer (its `image` input is the
//! layer's own picture, its `transform` input the `Transform3` that is
//! edited), so the solver is pure maths and the graph is changed only by
//! edits the host applies (and undoes) as it likes. A frame that clips names
//! a `Crop` node whose `rect` becomes the frame's rectangle. The solver
//! never guesses: a combination it will not perform is refused by the field
//! to change.
//!
//! Semantics follow FigCraft's layout engine (`crates/layout`): fixed / hug /
//! fill sizing within min/max, fill shares free space equally (`SizeMode::Fill`
//! carries no weight, so equal shares are stated where Figma would use flex
//! weights), wrapping lines whose cross size is their tallest item, grid
//! tracks fixed / percent-of-inner / flex-by-weight with explicit cells and
//! row-major auto-placement, absolute children excluded from flow, and
//! constraints (`Left`/`Right`/`Centre`/`Stretch`/`Scale`) applied when a
//! freeform frame, or an absolute child of an auto/grid frame, resizes.
//!
//! ## Stated rules
//!
//! - **Content box** is the frame rect minus `padding`. A frame's `rect` is
//!   authoritative at the root; [`LayoutRun::Resize`] replaces one frame's
//!   rect by name.
//! - **Hug** is the bounds of the leaf's own picture (the extent the plan
//!   gives its `Place`'s `image` input at the stated time), but a vector
//!   picture hugs its shape, not its canvas: a `VectorFill` or
//!   `VectorStroke`, or `Composite`s of only those (their union). The box is
//!   of the curves themselves (at their extrema, not their control points),
//!   every subpath whatever its op, not clipped to the canvas. A stroke adds
//!   its reach on every side: its widest width (`width` × the profile's
//!   largest multiplier) times 0, ½ or 1 for an `Inside`, `Centre` or
//!   `Outside` closed subpath, ½ for an open or dashed one (× √2 for an open
//!   one with square caps); a mitre's point past that is not counted. A text
//!   painter hugs its laid lines; an inverted fill, and any
//!   other picture, its extent. This box is also what placing puts on the
//!   leaf's rectangle.
//! - **Where a leaf is now** is its picture's top-left carried through its
//!   `Transform3` (`translate`, `rotate[2]`, `scale`, `anchor`; layout
//!   refuses a transform that rotates about X or Y, takes a `parent`, or
//!   animates `translate` or `scale`, since an edit would be overridden).
//! - **Placing** sets `scale = rect size / bounds size` (the sign of the
//!   existing scale is kept, so a mirror stays mirrored; a zero-size axis
//!   keeps its scale) and `translate` so the picture's top-left (on the
//!   canvas, so the far edge of a mirrored axis) lands on the rect's;
//!   rotation and anchor are kept.
//! - **Fill** on an auto-layout main axis shares the remaining space
//!   equally; clamps apply, violators are fixed at their clamp and the
//!   remainder is redistributed **once**. Fill on the cross axis takes the
//!   line's cross size under [`CrossAlign::Stretch`]. Wrap line-breaking
//!   counts a main-axis fill at its `min_width`/`min_height` (or 0).
//! - **Grid** tracks: `Fixed` pixels, `Percent` of the inner size (before
//!   gaps), `Flex` shares what is left by weight. `Flow` placement in a grid
//!   auto-places row-major into the next free cell; a full grid refuses by
//!   `placement`.
//! - **Absolute** children sit at frame origin + offset in every frame kind
//!   and keep that offset when the frame resizes. `Grid` placement outside
//!   a grid parent is refused.
//! - **Freeform** flow children start from where their picture is now,
//!   relative to the frame's stated rect; on resize their `Constraint`
//!   moves/sizes them from there (a zero old frame side refuses).
//! - **Nested frames**: in a freeform parent a nested frame keeps its stated
//!   rect relative to the parent's; in an auto/grid parent its natural size
//!   is its laid-out hug extent.
//! - **Clip**: [`FrameClip::Crop`] sets the `Crop` node's `rect` to the
//!   frame's rectangle, rounded outward to whole pixels.

use std::collections::{HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::document::{LineCap, StrokeAlign, VectorPath, VectorStroke};
use crate::error::PixlError;
use crate::graph::edit::Edit;
use crate::graph::nodes::transform3::Transform3;
use crate::graph::query::GraphView;
use crate::graph::{Graph, NodeKind, Rect, Resources, Uid, Value};
use crate::time::Time;

pub use crate::graph::query::RectF;

/// One node of a layout tree: a frame, or a leaf naming a placed picture.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LayoutNode {
    /// A rectangle that arranges children.
    Frame(FrameNode),
    /// A placed picture.
    Leaf(LeafNode),
}

/// Whether a frame cuts its contents to its rectangle.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum FrameClip {
    /// The frame only places its children.
    Unclipped,
    /// The `Crop` node `0` is set to the frame's rectangle (it must be a
    /// `Crop`, refused by `clip` otherwise).
    Crop(Uid),
}

/// A frame laid out inside `rect`. `name` is how a resize addresses it and
/// how the report keys it; names are unique in the tree.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameNode {
    /// Unique in the tree and not empty, refused by `…name`.
    pub name: String,
    /// Where the frame is, in canvas pixels; both sides above 0. A nested frame in an auto or grid
    /// parent is placed by that parent instead.
    pub rect: RectF,
    /// Whether the contents are cropped to the frame.
    pub clip: FrameClip,
    /// How the children are arranged.
    pub layout: LayoutSpec,
    /// The children, in flow order.
    pub children: Vec<LayoutNode>,
}

/// How a frame's children are placed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum LayoutSpec {
    /// Children keep their current document positions; constraints act
    /// on [`resize_frame`].
    Freeform,
    /// Children flow along one axis.
    AutoLayout(AutoLayoutSpec),
    /// Children sit in the cells of a track grid.
    Grid(GridSpec),
}

/// Figma-style flow: children along one axis, optionally wrapping.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AutoLayoutSpec {
    /// The main axis.
    pub direction: Axis,
    /// The space between neighbouring items and between wrapped lines, in pixels, finite and at
    /// least 0.
    pub gap: f32,
    /// `[left, top, right, bottom]`.
    pub padding: [f32; 4],
    /// Items that do not fit the main axis start a new line.
    pub wrap: bool,
    /// Where each item sits across its line.
    pub align_cross: CrossAlign,
}

/// Which axis an auto-layout flow runs along.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Axis {
    /// Left to right.
    Horizontal,
    /// Top to bottom.
    Vertical,
}

/// Cross-axis alignment within a line. `Stretch` is fill cross sizing:
/// a child whose cross size is `Fill` takes the line's cross size;
/// fixed/hug children keep their size at the line's start.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CrossAlign {
    /// At the line's top or left.
    Start,
    /// In the middle of the line.
    Centre,
    /// At the line's bottom or right.
    End,
    /// A `Fill` cross size takes the line's.
    Stretch,
}

/// A track grid: explicit columns and rows, sized as stated.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GridSpec {
    /// Column tracks, left to right; at least one.
    pub columns: Vec<GridTrack>,
    /// Row tracks, top to bottom; at least one.
    pub rows: Vec<GridTrack>,
    /// `[column gap, row gap]`.
    pub gap: [f32; 2],
    /// `[left, top, right, bottom]`.
    pub padding: [f32; 4],
}

/// One grid track size; every value finite and `> 0`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum GridTrack {
    /// Pixels.
    Fixed(f32),
    /// A share of the remaining space, proportional to the weight.
    Flex(f32),
    /// A percent of the inner size (before gaps).
    Percent(f32),
}

/// A leaf: the `Place` node `node`, sized by `size`, placed by `placement`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LeafNode {
    /// The `Place` node that places the picture; a node appears once in the tree.
    pub node: Uid,
    /// The size on each axis.
    pub size: SizeSpec,
    /// Where it goes in the parent.
    pub placement: Placement,
}

/// A leaf's size on both axes, with optional clamps (applied after
/// distribution; `min ≤ max` when both are stated).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SizeSpec {
    /// How the width is found.
    pub width: SizeMode,
    /// How the height is found.
    pub height: SizeMode,
    /// The least width in pixels, or `None`; not above `max_width`.
    pub min_width: Option<f32>,
    /// The greatest width in pixels, or `None`.
    pub max_width: Option<f32>,
    /// The least height in pixels, or `None`; not above `max_height`.
    pub min_height: Option<f32>,
    /// The greatest height in pixels, or `None`.
    pub max_height: Option<f32>,
}

/// How one axis of a leaf is sized.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SizeMode {
    /// Pixels, finite and at least 0.
    Fixed(f32),
    /// The layer's measured content size (see the module docs).
    Hug,
    /// Share of the space the context offers (stated per context).
    Fill,
}

/// Where a leaf sits in its parent frame.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum Placement {
    /// In the parent's flow (auto-place in a grid). The constraint is
    /// honoured in a freeform parent and ignored in auto/grid flow.
    Flow {
        /// How it follows a freeform frame that resizes.
        constraint: Constraint,
    },
    /// Excluded from flow: frame origin + `offset`, in every frame.
    Absolute {
        /// `[x, y]` in pixels from the frame's top left, finite.
        offset: [f32; 2],
    },
    /// A grid cell (0-based). Only meaningful in a grid parent.
    Grid {
        /// Column track index, from 0.
        column: u32,
        /// Row track index, from 0.
        row: u32,
        /// Columns covered, at least 1 and within the grid.
        col_span: u32,
        /// Rows covered, at least 1 and within the grid.
        row_span: u32,
    },
}

/// How a freeform child follows its frame when the frame resizes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Constraint {
    /// What happens across.
    pub horizontal: ConstraintH,
    /// What happens up and down.
    pub vertical: ConstraintV,
}

/// Horizontal constraint (see [`Constraint`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConstraintH {
    /// Keeps its distance from the left edge, and its width.
    Left,
    /// Keeps its distance from the right edge, and its width.
    Right,
    /// Moves by half the change in width.
    Centre,
    /// Keeps both edge distances, changing width.
    Stretch,
    /// Position and width scale with the frame's width.
    Scale,
}

/// Vertical constraint (see [`Constraint`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ConstraintV {
    /// Keeps its distance from the top edge, and its height.
    Top,
    /// Keeps its distance from the bottom edge, and its height.
    Bottom,
    /// Moves by half the change in height.
    Centre,
    /// Keeps both edge distances, changing height.
    Stretch,
    /// Position and height scale with the frame's height.
    Scale,
}

/// What a solve produced, in tree order (pre-order): a rectangle per frame
/// and leaf, in canvas pixels.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayoutReport {
    /// One entry per frame and leaf.
    pub rects: Vec<(LayoutKey, RectF)>,
}

/// What a rectangle in a [`LayoutReport`] belongs to.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum LayoutKey {
    /// A frame, by its name.
    Frame(String),
    /// A leaf, by its `Place` node.
    Leaf(Uid),
}

/// What to solve: the tree as stated, or with one frame at a new rectangle
/// (auto/grid frames reflow, freeform frames and absolute children apply
/// their constraints and offsets from the frame's stated rect to the new one).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub enum LayoutRun {
    /// The tree as stated.
    Solve,
    Resize {
        /// The name of a frame in the tree, refused by `run.frame` otherwise.
        frame: String,
        /// Its new rectangle in canvas pixels, every value finite.
        rect: RectF,
    },
}

/// The graph a layout reads: its view (extents), the time bounds are taken
/// at, and the canvas (the extent a root leaf's `Fill` is measured against).
pub struct LayoutScene<'a> {
    /// The graph whose pictures are measured; it is not changed.
    pub view: &'a GraphView,
    /// The time at which pictures are measured.
    pub at: Time,
    /// The canvas rectangle, in pixels, that a root leaf's `Fill` runs to.
    pub canvas: Rect,
}

const MAX_DEPTH: usize = 256;

/// A grid cell: (column, row, column span, row span).
type GridCellPos = (usize, usize, usize, usize);

// ── Validation ───────────────────────────────────────────────────────────────

fn inv(field: &str, detail: impl Into<String>) -> PixlError {
    PixlError::invalid(field, detail.into())
}

fn finite(field: impl std::fmt::Display, v: f32) -> Result<(), PixlError> {
    if v.is_finite() {
        Ok(())
    } else {
        Err(inv(&field.to_string(), format!("must be finite, got {v}")))
    }
}

fn nonneg(field: &str, v: f32) -> Result<(), PixlError> {
    finite(field, v)?;
    if v < 0.0 {
        Err(inv(field, format!("must be at least 0, got {v}")))
    } else {
        Ok(())
    }
}

fn clamp_size(v: f32, min: Option<f32>, max: Option<f32>) -> f32 {
    let mut v = if v.is_finite() { v.max(0.0) } else { 0.0 };
    if let Some(m) = max {
        v = v.min(m.max(0.0));
    }
    if let Some(m) = min {
        v = v.max(m.max(0.0));
    }
    v
}

fn validate_size_mode(mode: &SizeMode, field: &str) -> Result<(), PixlError> {
    if let SizeMode::Fixed(v) = mode {
        nonneg(field, *v)?;
    }
    Ok(())
}

fn validate_size_spec(spec: &SizeSpec, field: &str) -> Result<(), PixlError> {
    validate_size_mode(&spec.width, &format!("{field}.width"))?;
    validate_size_mode(&spec.height, &format!("{field}.height"))?;
    for (v, name) in [
        (spec.min_width, "min_width"),
        (spec.max_width, "max_width"),
        (spec.min_height, "min_height"),
        (spec.max_height, "max_height"),
    ] {
        if let Some(v) = v {
            nonneg(&format!("{field}.{name}"), v)?;
        }
    }
    if let (Some(lo), Some(hi)) = (spec.min_width, spec.max_width)
        && lo > hi
    {
        return Err(inv(
            &format!("{field}.min_width"),
            format!("min_width {lo} exceeds max_width {hi} — state min ≤ max"),
        ));
    }
    if let (Some(lo), Some(hi)) = (spec.min_height, spec.max_height)
        && lo > hi
    {
        return Err(inv(
            &format!("{field}.min_height"),
            format!("min_height {lo} exceeds max_height {hi} — state min ≤ max"),
        ));
    }
    Ok(())
}

fn validate_padding(padding: [f32; 4], field: &str) -> Result<(), PixlError> {
    for (i, v) in padding.iter().enumerate() {
        nonneg(&format!("{field}[{i}]"), *v)?;
    }
    Ok(())
}

fn validate_track(track: &GridTrack, field: &str) -> Result<(), PixlError> {
    let v = match track {
        GridTrack::Fixed(v) | GridTrack::Flex(v) | GridTrack::Percent(v) => v,
    };
    finite(field, *v)?;
    if *v <= 0.0 {
        Err(inv(
            field,
            format!("a grid track must be greater than 0, got {v}"),
        ))
    } else {
        Ok(())
    }
}

fn validate_grid_place(
    column: u32,
    row: u32,
    col_span: u32,
    row_span: u32,
    cols: usize,
    rows: usize,
    field: &str,
) -> Result<(), PixlError> {
    if col_span == 0 || row_span == 0 {
        return Err(inv(
            field,
            format!("spans must be at least 1, got col_span {col_span}, row_span {row_span}"),
        ));
    }
    let c = column as usize;
    let r = row as usize;
    if c + col_span as usize > cols || r + row_span as usize > rows {
        return Err(inv(
            field,
            format!(
                "cell (column {column}, row {row}) spanning {col_span}×{row_span} falls outside the {cols}×{rows} grid — state a cell within the tracks"
            ),
        ));
    }
    Ok(())
}

/// The box, `[x0, y0, x1, y1]`, of the curves of `path` as `stroke` paints
/// them (the fill's, with no stroke): every subpath whatever its op, each
/// segment at its ends and where an axis of its derivative is 0, grown by the
/// stroke's reach (see the module docs). `None` with no knot.
fn shape_box(path: &VectorPath, stroke: Option<&VectorStroke>) -> Option<[f64; 4]> {
    let boxes = path.subpaths.iter().filter_map(|sp| {
        let first = sp.knots.first()?.anchor.map(f64::from);
        let (mut lo, mut hi) = (first, first);
        let segments = sp.knots.len() - usize::from(!sp.closed);
        let next = sp.knots.iter().cycle().skip(1);
        for (a, b) in sp.knots.iter().zip(next).take(segments) {
            for (axis, (lo, hi)) in lo.iter_mut().zip(&mut hi).enumerate() {
                let [p0, p1, p2, p3] =
                    [a.anchor, a.out_ctrl, b.in_ctrl, b.anchor].map(|p| f64::from(p[axis]));
                // The derivative over 3 is `qa t² + qb t + qc`.
                let (d0, d1, d2) = (p1 - p0, p2 - p1, p3 - p2);
                let (qa, qb, qc) = (d0 - 2.0 * d1 + d2, 2.0 * (d1 - d0), d0);
                let q = -0.5 * (qb + (qb * qb - 4.0 * qa * qc).sqrt().copysign(qb));
                // A root that does not exist is NaN or infinite, outside 0..1.
                let turns = [q / qa, qc / q]
                    .into_iter()
                    .filter(|t| *t > 0.0 && *t < 1.0);
                for t in turns.chain([1.0]) {
                    let u = 1.0 - t;
                    let v = u * u * u * p0
                        + 3.0 * u * u * t * p1
                        + 3.0 * u * t * t * p2
                        + t * t * t * p3;
                    *lo = lo.min(v);
                    *hi = hi.max(v);
                }
            }
        }
        let reach = stroke.map_or(0.0, |s| {
            let widest = s
                .width_profile
                .as_ref()
                .map_or(1.0, |p| p.points.iter().fold(0.0f32, |m, (_, k)| m.max(*k)));
            let width = f64::from(s.width) * f64::from(widest);
            // Open subpaths and dots have ends; they and dashes are centred.
            let ends = !sp.closed || lo == hi;
            if !ends && s.dashes.is_empty() {
                match s.align {
                    StrokeAlign::Inside => 0.0,
                    StrokeAlign::Centre => width / 2.0,
                    StrokeAlign::Outside => width,
                }
            } else {
                match s.cap {
                    // A square cap's corner, at any direction of the end.
                    LineCap::Square if ends => width / 2.0 * std::f64::consts::SQRT_2,
                    LineCap::Butt | LineCap::Round | LineCap::Square => width / 2.0,
                }
            }
        });
        Some([lo[0] - reach, lo[1] - reach, hi[0] + reach, hi[1] + reach])
    });
    boxes.reduce(union)
}

fn union(a: [f64; 4], b: [f64; 4]) -> [f64; 4] {
    [
        a[0].min(b[0]),
        a[1].min(b[1]),
        a[2].max(b[2]),
        a[3].max(b[3]),
    ]
}

/// What a leaf's picture hugs when it is vector content: a `VectorFill` or
/// `VectorStroke`, or `Composite`s of nothing but those. The box of its
/// shapes in layer space (a text painter's is its laid lines'); `None` for
/// any other picture, and for one holding an inverted fill, whose shape is
/// the canvas. Refused when the shapes are empty.
fn vector_bounds(
    view: &GraphView,
    picture: Uid,
    at: Time,
    field: &str,
) -> Result<Option<RectF>, PixlError> {
    let node = |uid: Uid| view.graph().nodes.iter().find(|n| n.uid == uid);
    let from = |uid: Uid, port: &str| {
        node(uid)?
            .inputs
            .iter()
            .find(|i| i.port == port)
            .map(|i| i.from)
    };
    let mut boxes: Vec<[f64; 4]> = Vec::new();
    let mut open = vec![picture];
    let mut seen = HashSet::new();
    while let Some(uid) = open.pop() {
        if !seen.insert(uid) {
            continue;
        }
        let stroke = match node(uid).map(|n| &*n.kind) {
            Some(NodeKind::Composite(_)) => {
                open.extend(["under", "over"].iter().filter_map(|p| from(uid, p)));
                continue;
            }
            Some(NodeKind::VectorFill(_)) => None,
            Some(NodeKind::VectorStroke(s)) => Some(&s.stroke),
            _ => return Ok(None),
        };
        let geometry = from(uid, "geometry")
            .ok_or_else(|| inv(field, format!("{uid} has nothing on its geometry port")))?;
        let laid = match node(geometry).map(|n| &*n.kind) {
            Some(NodeKind::GlyphOutlines(_)) => from(geometry, "glyphs")
                .filter(|&g| matches!(node(g).map(|n| &*n.kind), Some(NodeKind::TextLayout(_)))),
            _ => None,
        };
        if let Some(laid) = laid {
            let r = text_bounds(view, laid, at, field)?;
            let (x, y) = (r.x as f64, r.y as f64);
            boxes.push([x, y, x + f64::from(r.width), y + f64::from(r.height)]);
            continue;
        }
        let Value::Geometry(path) = view.value(geometry, at)? else {
            return Err(inv(field, format!("{geometry} made no geometry")));
        };
        if path.inverted && stroke.is_none() {
            return Ok(None);
        }
        boxes.extend(shape_box(&path, stroke));
    }
    let [x0, y0, x1, y1] = boxes.into_iter().reduce(union).ok_or_else(|| {
        inv(
            field,
            format!("the picture {picture} has no shape, so it has no bounds"),
        )
    })?;
    Ok(Some(RectF {
        x: x0 as f32,
        y: y0 as f32,
        width: (x1 - x0) as f32,
        height: (y1 - y0) as f32,
    }))
}

/// A text leaf's hug: the union of its laid lines' bounds, from the real
/// shaped and laid glyphs (`crate::text::layout::metrics`, the fonts in the
/// view's resources), never an advance guessed per character.
fn text_bounds(view: &GraphView, laid: Uid, at: Time, field: &str) -> Result<Rect, PixlError> {
    let Value::Glyphs(glyphs) = view.value(laid, at)? else {
        return Err(inv(field, format!("the TextLayout {laid} made no glyphs")));
    };
    let report = crate::text::layout::metrics(&glyphs)?;
    let [x0, y0, x1, y1] = report.bounds.ok_or_else(|| {
        inv(
            field,
            format!("the text {laid} laid no line, so it has no bounds"),
        )
    })?;
    Ok(Rect::around(
        f64::from(x0),
        f64::from(y0),
        f64::from(x1),
        f64::from(y1),
    ))
}

/// The two nodes a leaf names: the `Place` node's `image` input (the
/// layer's picture) and its `transform` input, a `Transform3` that layout
/// may edit.
fn place_parts(
    graph: &Graph,
    place: Uid,
    field: &str,
) -> Result<(Uid, Uid, Transform3), PixlError> {
    let node = |uid: Uid| graph.nodes.iter().find(|n| n.uid == uid);
    let p = node(place).ok_or_else(|| inv(field, format!("no node has uid {place}")))?;
    if !matches!(*p.kind, NodeKind::Place(_)) {
        return Err(inv(
            field,
            format!(
                "{place} is a {}, not a Place — a leaf names the node that places a layer",
                p.kind.name()
            ),
        ));
    }
    let edge = |port: &str| {
        p.inputs
            .iter()
            .find(|i| i.port == port)
            .map(|i| i.from)
            .ok_or_else(|| {
                inv(
                    field,
                    format!("the Place {place} has nothing on its {port} port"),
                )
            })
    };
    let (image, transform) = (edge("image")?, edge("transform")?);
    let t = node(transform).ok_or_else(|| inv(field, format!("no node has uid {transform}")))?;
    let NodeKind::Transform3(payload) = &*t.kind else {
        return Err(inv(
            field,
            format!(
                "the Place {place}'s transform is a {}, not a Transform3",
                t.kind.name()
            ),
        ));
    };
    if !t.inputs.is_empty() {
        return Err(inv(
            field,
            format!(
                "the Transform3 {transform} takes a parent; layout edits a transform that stands alone"
            ),
        ));
    }
    if let Some(c) = t
        .curves
        .iter()
        .find(|c| c.path.starts_with("/translate") || c.path.starts_with("/scale"))
    {
        return Err(inv(
            field,
            format!(
                "the Transform3 {transform} animates {}; remove the curve, an edit would be overridden by it",
                c.path
            ),
        ));
    }
    if payload.rotate[0] != 0.0 || payload.rotate[1] != 0.0 {
        return Err(inv(
            field,
            format!("the Transform3 {transform} rotates about X or Y; layout places flat layers"),
        ));
    }
    Ok((image, transform, payload.clone()))
}

fn validate_node(
    node: &LayoutNode,
    path: &str,
    parent: Option<&LayoutSpec>,
    graph: &Graph,
    seen: &mut HashMap<String, String>,
) -> Result<(), PixlError> {
    match node {
        LayoutNode::Frame(frame) => {
            let name_field = format!("{path}.name");
            if frame.name.is_empty() {
                return Err(inv(
                    &name_field,
                    "a frame needs a name — a resize addresses it by name",
                ));
            }
            if let Some(first) = seen.get(&frame.name) {
                return Err(inv(
                    &name_field,
                    format!(
                        "name '{}' is already used at {first} — frame names must be unique in the tree",
                        frame.name
                    ),
                ));
            }
            seen.insert(frame.name.clone(), path.to_string());
            if let FrameClip::Crop(crop) = frame.clip {
                let field = format!("{path}.clip");
                let n = graph
                    .nodes
                    .iter()
                    .find(|n| n.uid == crop)
                    .ok_or_else(|| inv(&field, format!("no node has uid {crop}")))?;
                if !matches!(*n.kind, NodeKind::Crop(_)) {
                    return Err(inv(
                        &field,
                        format!("{crop} is a {}, not a Crop", n.kind.name()),
                    ));
                }
            }
            finite(format_args!("{path}.rect.x"), frame.rect.x)?;
            finite(format_args!("{path}.rect.y"), frame.rect.y)?;
            for (v, name) in [(frame.rect.width, "width"), (frame.rect.height, "height")] {
                finite(format_args!("{path}.rect.{name}"), v)?;
                if v <= 0.0 {
                    return Err(inv(
                        &format!("{path}.rect.{name}"),
                        format!("a frame's {name} must be greater than 0 for layout, got {v}"),
                    ));
                }
            }
            match &frame.layout {
                LayoutSpec::Freeform => {}
                LayoutSpec::AutoLayout(al) => {
                    nonneg(&format!("{path}.layout.gap"), al.gap)?;
                    validate_padding(al.padding, &format!("{path}.layout.padding"))?;
                }
                LayoutSpec::Grid(g) => {
                    if g.columns.is_empty() {
                        return Err(inv(
                            &format!("{path}.layout.columns"),
                            "a grid needs at least one column track",
                        ));
                    }
                    if g.rows.is_empty() {
                        return Err(inv(
                            &format!("{path}.layout.rows"),
                            "a grid needs at least one row track",
                        ));
                    }
                    for (i, t) in g.columns.iter().enumerate() {
                        validate_track(t, &format!("{path}.layout.columns[{i}]"))?;
                    }
                    for (i, t) in g.rows.iter().enumerate() {
                        validate_track(t, &format!("{path}.layout.rows[{i}]"))?;
                    }
                    nonneg(&format!("{path}.layout.gap[0]"), g.gap[0])?;
                    nonneg(&format!("{path}.layout.gap[1]"), g.gap[1])?;
                    validate_padding(g.padding, &format!("{path}.layout.padding"))?;
                }
            }
            for (i, child) in frame.children.iter().enumerate() {
                validate_node(
                    child,
                    &format!("{path}.children[{i}]"),
                    Some(&frame.layout),
                    graph,
                    seen,
                )?;
            }
            Ok(())
        }
        LayoutNode::Leaf(leaf) => {
            let node_field = format!("{path}.node");
            let key = leaf.node.to_string();
            if let Some(first) = seen.get(&key) {
                return Err(inv(
                    &node_field,
                    format!("{key} is already used at {first} — a layer is laid out once"),
                ));
            }
            seen.insert(key, path.to_string());
            place_parts(graph, leaf.node, &node_field)?;
            validate_size_spec(&leaf.size, &format!("{path}.size"))?;
            match &leaf.placement {
                Placement::Flow { .. } => Ok(()),
                Placement::Absolute { offset } => {
                    finite(format_args!("{path}.placement.offset[0]"), offset[0])?;
                    finite(format_args!("{path}.placement.offset[1]"), offset[1])?;
                    Ok(())
                }
                Placement::Grid {
                    column,
                    row,
                    col_span,
                    row_span,
                } => match parent {
                    Some(LayoutSpec::Grid(g)) => validate_grid_place(
                        *column,
                        *row,
                        *col_span,
                        *row_span,
                        g.columns.len(),
                        g.rows.len(),
                        &format!("{path}.placement"),
                    ),
                    Some(LayoutSpec::Freeform | LayoutSpec::AutoLayout(_)) | None => Err(inv(
                        &format!("{path}.placement"),
                        "a Grid placement is only meaningful in a grid parent — state Flow or Absolute here",
                    )),
                },
            }
        }
    }
}

// ── Measurement ──────────────────────────────────────────────────────────────

/// A placed layer as the graph states it: its picture's bounds in layer
/// space and the transform that carries them to the canvas.
#[derive(Clone)]
struct LeafGeometry {
    bounds: RectF,
    transform_node: Uid,
    transform: Transform3,
}

impl LeafGeometry {
    fn read(
        view: &GraphView,
        place: Uid,
        at: Time,
        field: &str,
    ) -> Result<LeafGeometry, PixlError> {
        let (image, transform_node, transform) = place_parts(view.graph(), place, field)?;
        let bounds = match vector_bounds(view, image, at, field)? {
            Some(shape) => shape,
            None => RectF::of(view.bounds(image, at)?),
        };
        Ok(LeafGeometry {
            bounds,
            transform_node,
            transform,
        })
    }

    /// The layer-space corner that lands on the canvas's top-left under
    /// `scale`: the far edge on a mirrored axis.
    fn leading_corner(&self, scale: [f64; 3]) -> [f64; 2] {
        let lead =
            |start: f32, size: f32, s: f64| f64::from(if s < 0.0 { start + size } else { start });
        let b = self.bounds;
        [lead(b.x, b.width, scale[0]), lead(b.y, b.height, scale[1])]
    }

    /// Where the picture's top-left is on the canvas now.
    fn top_left(&self) -> [f32; 2] {
        let m = self.transform.local();
        let [bx, by] = self.leading_corner(self.transform.scale);
        [
            (m[0] * bx + m[4] * by + m[12]) as f32,
            (m[1] * bx + m[5] * by + m[13]) as f32,
        ]
    }

    /// The edits that make the picture fill `rect`: `scale` to its size
    /// (sign kept) and `translate` so the top-left lands on the rect's.
    fn place_edits(&self, rect: RectF) -> Vec<Edit> {
        let t = &self.transform;
        let fit = |size: f32, have: f32, now: f64| {
            if size > 0.0 {
                f64::from(rect_axis_sign(now)) * f64::from(have) / f64::from(size)
            } else {
                now
            }
        };
        let scale = [
            fit(self.bounds.width, rect.width, t.scale[0]),
            fit(self.bounds.height, rect.height, t.scale[1]),
            t.scale[2],
        ];
        let (s, c) = t.rotate[2].to_radians().sin_cos();
        let [bx, by] = self.leading_corner(scale);
        let q = [
            scale[0] * bx - t.anchor[0] * scale[0],
            scale[1] * by - t.anchor[1] * scale[1],
        ];
        let translate = [
            f64::from(rect.x) - (c * q[0] - s * q[1]),
            f64::from(rect.y) - (s * q[0] + c * q[1]),
            t.translate[2],
        ];
        [
            ("/scale", scale, t.scale),
            ("/translate", translate, t.translate),
        ]
        .into_iter()
        .filter(|(_, new, now)| new != now)
        .map(|(path, new, _)| Edit::SetParam {
            uid: self.transform_node,
            path: path.to_string(),
            value: serde_json::json!(new),
        })
        .collect()
    }
}

fn rect_axis_sign(v: f64) -> f32 {
    if v < 0.0 { -1.0 } else { 1.0 }
}

// ── Solver ───────────────────────────────────────────────────────────────────

struct Solver<'a> {
    scene: &'a LayoutScene<'a>,
    overrides: &'a HashMap<String, RectF>,
    rects: Vec<(LayoutKey, RectF)>,
    geometry: HashMap<Uid, LeafGeometry>,
}

fn axis_nat(mode: SizeMode, hug: f32, min: Option<f32>, max: Option<f32>) -> f32 {
    let v = match mode {
        SizeMode::Fixed(v) => v,
        SizeMode::Hug | SizeMode::Fill => hug,
    };
    clamp_size(v, min, max)
}

fn is_absolute(node: &LayoutNode) -> bool {
    matches!(
        node,
        LayoutNode::Leaf(LeafNode {
            placement: Placement::Absolute { .. },
            ..
        })
    )
}

impl<'a> Solver<'a> {
    fn geometry(&mut self, leaf: &LeafNode) -> Result<LeafGeometry, PixlError> {
        if let Some(g) = self.geometry.get(&leaf.node) {
            return Ok(g.clone());
        }
        let g = LeafGeometry::read(self.scene.view, leaf.node, self.scene.at, "node")?;
        self.geometry.insert(leaf.node, g.clone());
        Ok(g)
    }

    fn measure_leaf(&mut self, leaf: &LeafNode) -> Result<[f32; 2], PixlError> {
        let b = self.geometry(leaf)?.bounds;
        Ok([b.width, b.height])
    }

    /// Where a leaf's picture currently sits on the canvas.
    fn current_xy(&mut self, leaf: &LeafNode) -> Result<[f32; 2], PixlError> {
        Ok(self.geometry(leaf)?.top_left())
    }

    /// A child's natural (fixed/hug) size: a leaf measured, a nested
    /// frame at its hug extent.
    fn child_nat(&mut self, child: &LayoutNode, depth: usize) -> Result<[f32; 2], PixlError> {
        match child {
            LayoutNode::Leaf(leaf) => {
                let hug = self.measure_leaf(leaf)?;
                Ok([
                    axis_nat(
                        leaf.size.width,
                        hug[0],
                        leaf.size.min_width,
                        leaf.size.max_width,
                    ),
                    axis_nat(
                        leaf.size.height,
                        hug[1],
                        leaf.size.min_height,
                        leaf.size.max_height,
                    ),
                ])
            }
            LayoutNode::Frame(frame) => {
                let (w, h) = self.frame_hug(frame, depth + 1)?;
                Ok([w, h])
            }
        }
    }

    fn frame_hug(&mut self, frame: &FrameNode, depth: usize) -> Result<(f32, f32), PixlError> {
        if depth > MAX_DEPTH {
            return Err(inv(
                "root",
                "the layout tree nests past 256 frames — state a shallower tree",
            ));
        }
        match &frame.layout {
            LayoutSpec::Freeform => {
                let mut extent = [0.0f32, 0.0f32];
                for child in &frame.children {
                    let (rel, size) = match child {
                        LayoutNode::Leaf(leaf) => {
                            let rel = match &leaf.placement {
                                Placement::Absolute { offset } => *offset,
                                Placement::Flow { .. } | Placement::Grid { .. } => {
                                    let cur = self.current_xy(leaf)?;
                                    [cur[0] - frame.rect.x, cur[1] - frame.rect.y]
                                }
                            };
                            (rel, self.child_nat(child, depth)?)
                        }
                        LayoutNode::Frame(inner) => (
                            [inner.rect.x - frame.rect.x, inner.rect.y - frame.rect.y],
                            [inner.rect.width, inner.rect.height],
                        ),
                    };
                    extent[0] = extent[0].max(rel[0] + size[0]);
                    extent[1] = extent[1].max(rel[1] + size[1]);
                }
                Ok((extent[0].max(0.0), extent[1].max(0.0)))
            }
            LayoutSpec::AutoLayout(al) => {
                let horizontal = al.direction == Axis::Horizontal;
                let mut main = 0.0f32;
                let mut cross = 0.0f32;
                let mut n = 0usize;
                for child in &frame.children {
                    if is_absolute(child) {
                        continue;
                    }
                    let size = self.child_nat(child, depth)?;
                    let (m, c) = if horizontal {
                        (size[0], size[1])
                    } else {
                        (size[1], size[0])
                    };
                    main += m;
                    cross = cross.max(c);
                    n += 1;
                }
                if n > 1 {
                    main += al.gap * (n - 1) as f32;
                }
                let pads = if horizontal {
                    [al.padding[0] + al.padding[2], al.padding[1] + al.padding[3]]
                } else {
                    [al.padding[1] + al.padding[3], al.padding[0] + al.padding[2]]
                };
                Ok(if horizontal {
                    (main + pads[0], cross + pads[1])
                } else {
                    (cross + pads[1], main + pads[0])
                })
            }
            LayoutSpec::Grid(g) => {
                let placed = self.grid_cells(frame, g)?;
                let mut col_content = vec![0.0f32; g.columns.len()];
                let mut row_content = vec![0.0f32; g.rows.len()];
                let mut naturals: Vec<[f32; 2]> = Vec::new();
                for child in &frame.children {
                    if is_absolute(child) {
                        naturals.push([0.0, 0.0]);
                    } else {
                        naturals.push(self.child_nat(child, depth)?);
                    }
                }
                for (i, cell) in placed.iter().enumerate() {
                    let Some((col, row, cs, rs)) = *cell else {
                        continue;
                    };
                    let size = naturals[i];
                    if cs == 1 {
                        col_content[col] = col_content[col].max(size[0]);
                    }
                    if rs == 1 {
                        row_content[row] = row_content[row].max(size[1]);
                    }
                }
                grow_spans(&placed, &naturals, &mut col_content, g.gap[0], true);
                grow_spans(&placed, &naturals, &mut row_content, g.gap[1], false);
                let col_size: Vec<f32> = g
                    .columns
                    .iter()
                    .enumerate()
                    .map(|(i, t)| match t {
                        GridTrack::Fixed(v) => *v,
                        GridTrack::Flex(_) | GridTrack::Percent(_) => col_content[i],
                    })
                    .collect();
                let row_size: Vec<f32> = g
                    .rows
                    .iter()
                    .enumerate()
                    .map(|(i, t)| match t {
                        GridTrack::Fixed(v) => *v,
                        GridTrack::Flex(_) | GridTrack::Percent(_) => row_content[i],
                    })
                    .collect();
                let w: f32 = col_size.iter().sum::<f32>()
                    + g.gap[0] * (col_size.len().saturating_sub(1)) as f32
                    + g.padding[0]
                    + g.padding[2];
                let h: f32 = row_size.iter().sum::<f32>()
                    + g.gap[1] * (row_size.len().saturating_sub(1)) as f32
                    + g.padding[1]
                    + g.padding[3];
                Ok((w, h))
            }
        }
    }

    /// Grid cells for every child index (`None` for absolute children).
    fn grid_cells(
        &mut self,
        frame: &FrameNode,
        g: &GridSpec,
    ) -> Result<Vec<Option<GridCellPos>>, PixlError> {
        let cols = g.columns.len();
        let rows = g.rows.len();
        let mut occ = vec![vec![false; cols]; rows];
        let mut cells: Vec<Option<GridCellPos>> = vec![None; frame.children.len()];
        // Explicit cells first.
        for (i, child) in frame.children.iter().enumerate() {
            if let LayoutNode::Leaf(LeafNode {
                placement:
                    Placement::Grid {
                        column,
                        row,
                        col_span,
                        row_span,
                    },
                ..
            }) = child
            {
                let (c, r, cs, rs) = (
                    *column as usize,
                    *row as usize,
                    *col_span as usize,
                    *row_span as usize,
                );
                validate_grid_place(*column, *row, *col_span, *row_span, cols, rows, "placement")?;
                for row_cells in occ.iter_mut().skip(r).take(rs) {
                    for cell in row_cells.iter_mut().skip(c).take(cs) {
                        *cell = true;
                    }
                }
                cells[i] = Some((c, r, cs, rs));
            }
        }
        // The rest auto-place row-major from a cursor.
        let (mut cur_r, mut cur_c) = (0usize, 0usize);
        for (i, child) in frame.children.iter().enumerate() {
            if is_absolute(child) || cells[i].is_some() {
                continue;
            }
            let field = match child {
                LayoutNode::Leaf(leaf) => format!("{}.placement", leaf.node),
                LayoutNode::Frame(f) => format!("{}.placement", f.name),
            };
            let mut found = None;
            'scan: for (r, row_cells) in occ.iter().enumerate().skip(cur_r) {
                let start_c = if r == cur_r { cur_c } else { 0 };
                for (c, &taken) in row_cells.iter().enumerate().skip(start_c) {
                    if !taken {
                        found = Some((c, r));
                        break 'scan;
                    }
                }
            }
            let Some((c, r)) = found else {
                return Err(inv(
                    &field,
                    "the grid has no free cell left for this child — state a Grid placement within the tracks, or add tracks",
                ));
            };
            occ[r][c] = true;
            cells[i] = Some((c, r, 1, 1));
            cur_r = r;
            cur_c = c + 1;
            if cur_c >= cols {
                cur_c = 0;
                cur_r = r + 1;
            }
        }
        Ok(cells.into_iter().collect())
    }

    fn absolute_rect(
        &mut self,
        leaf: &LeafNode,
        frame_rect: RectF,
        padding: [f32; 4],
    ) -> Result<RectF, PixlError> {
        let Placement::Absolute { offset } = leaf.placement else {
            return Err(inv(
                &format!("{}.placement", leaf.node),
                "not an absolute placement",
            ));
        };
        let hug = self.measure_leaf(leaf)?;
        let inner_w = (frame_rect.width - padding[0] - padding[2]).max(0.0);
        let inner_h = (frame_rect.height - padding[1] - padding[3]).max(0.0);
        let w = match leaf.size.width {
            SizeMode::Fixed(v) => v,
            SizeMode::Hug => hug[0],
            SizeMode::Fill => (inner_w - offset[0]).max(0.0),
        };
        let h = match leaf.size.height {
            SizeMode::Fixed(v) => v,
            SizeMode::Hug => hug[1],
            SizeMode::Fill => (inner_h - offset[1]).max(0.0),
        };
        Ok(RectF {
            x: frame_rect.x + offset[0],
            y: frame_rect.y + offset[1],
            width: clamp_size(w, leaf.size.min_width, leaf.size.max_width),
            height: clamp_size(h, leaf.size.min_height, leaf.size.max_height),
        })
    }

    fn solve_frame(
        &mut self,
        frame: &FrameNode,
        assigned: RectF,
        depth: usize,
    ) -> Result<(), PixlError> {
        if depth > MAX_DEPTH {
            return Err(inv(
                "root",
                "the layout tree nests past 256 frames — state a shallower tree",
            ));
        }
        self.rects
            .push((LayoutKey::Frame(frame.name.clone()), assigned));
        let padding = match &frame.layout {
            LayoutSpec::AutoLayout(al) => al.padding,
            LayoutSpec::Grid(g) => g.padding,
            LayoutSpec::Freeform => [0.0; 4],
        };
        let child_rects = match &frame.layout {
            LayoutSpec::Freeform => self.freeform_rects(frame, assigned, depth)?,
            LayoutSpec::AutoLayout(al) => self.auto_rects(frame, assigned, *al, depth)?,
            LayoutSpec::Grid(g) => self.grid_rects(frame, assigned, g, padding, depth)?,
        };
        for (child, rect) in frame.children.iter().zip(child_rects) {
            match child {
                LayoutNode::Leaf(leaf) => self.rects.push((LayoutKey::Leaf(leaf.node), rect)),
                LayoutNode::Frame(inner) => {
                    let inner_assigned = match self.overrides.get(&inner.name) {
                        Some(r) => *r,
                        None => rect,
                    };
                    self.solve_frame(inner, inner_assigned, depth + 1)?;
                }
            }
        }
        Ok(())
    }

    fn freeform_rects(
        &mut self,
        frame: &FrameNode,
        assigned: RectF,
        _depth: usize,
    ) -> Result<Vec<RectF>, PixlError> {
        let old = frame.rect;
        let mut out = Vec::with_capacity(frame.children.len());
        for child in &frame.children {
            match child {
                LayoutNode::Leaf(leaf) => {
                    let rect = match &leaf.placement {
                        Placement::Absolute { .. } => {
                            self.absolute_rect(leaf, assigned, [0.0; 4])?
                        }
                        Placement::Grid { .. } => {
                            return Err(inv(
                                &format!("{}.placement", leaf.node),
                                "a Grid placement needs a grid parent — state Flow or Absolute here",
                            ));
                        }
                        Placement::Flow { constraint } => {
                            let cur = self.current_xy(leaf)?;
                            let rel = [cur[0] - old.x, cur[1] - old.y];
                            let hug = self.measure_leaf(leaf)?;
                            let base_w = match leaf.size.width {
                                SizeMode::Fixed(v) => v,
                                SizeMode::Hug => hug[0],
                                SizeMode::Fill => (old.width - rel[0]).max(0.0),
                            };
                            let base_h = match leaf.size.height {
                                SizeMode::Fixed(v) => v,
                                SizeMode::Hug => hug[1],
                                SizeMode::Fill => (old.height - rel[1]).max(0.0),
                            };
                            let base_w =
                                clamp_size(base_w, leaf.size.min_width, leaf.size.max_width);
                            let base_h =
                                clamp_size(base_h, leaf.size.min_height, leaf.size.max_height);
                            let (rx, w) = apply_h(
                                rel[0],
                                base_w,
                                old.width,
                                assigned.width,
                                constraint.horizontal,
                                &format!("{}.placement.constraint.horizontal", leaf.node),
                            )?;
                            let (ry, h) = apply_v(
                                rel[1],
                                base_h,
                                old.height,
                                assigned.height,
                                constraint.vertical,
                                &format!("{}.placement.constraint.vertical", leaf.node),
                            )?;
                            RectF {
                                x: assigned.x + rx,
                                y: assigned.y + ry,
                                width: clamp_size(w, leaf.size.min_width, leaf.size.max_width),
                                height: clamp_size(h, leaf.size.min_height, leaf.size.max_height),
                            }
                        }
                    };
                    out.push(rect);
                }
                LayoutNode::Frame(inner) => {
                    out.push(RectF {
                        x: assigned.x + (inner.rect.x - old.x),
                        y: assigned.y + (inner.rect.y - old.y),
                        width: inner.rect.width,
                        height: inner.rect.height,
                    });
                }
            }
        }
        Ok(out)
    }

    fn auto_rects(
        &mut self,
        frame: &FrameNode,
        assigned: RectF,
        al: AutoLayoutSpec,
        depth: usize,
    ) -> Result<Vec<RectF>, PixlError> {
        let horizontal = al.direction == Axis::Horizontal;
        let inner_x = assigned.x + al.padding[0];
        let inner_y = assigned.y + al.padding[1];
        let inner_w = (assigned.width - al.padding[0] - al.padding[2]).max(0.0);
        let inner_h = (assigned.height - al.padding[1] - al.padding[3]).max(0.0);
        let (inner_main, inner_cross) = if horizontal {
            (inner_w, inner_h)
        } else {
            (inner_h, inner_w)
        };
        let (main_start, cross_start) = if horizontal {
            (inner_x, inner_y)
        } else {
            (inner_y, inner_x)
        };

        struct Item {
            idx: usize,
            main_nat: f32,
            cross_nat: f32,
            fill_main: bool,
            fill_cross: bool,
            min_main: Option<f32>,
            max_main: Option<f32>,
            min_cross: Option<f32>,
            max_cross: Option<f32>,
            main_size: f32,
            cross_size: f32,
        }
        let mut out: Vec<Option<RectF>> = vec![None; frame.children.len()];
        let mut items: Vec<Item> = Vec::new();
        for (i, child) in frame.children.iter().enumerate() {
            if let LayoutNode::Leaf(leaf) = child
                && matches!(leaf.placement, Placement::Absolute { .. })
            {
                out[i] = Some(self.absolute_rect(leaf, assigned, al.padding)?);
                continue;
            }
            let nat = self.child_nat(child, depth)?;
            let (main_nat, cross_nat) = if horizontal {
                (nat[0], nat[1])
            } else {
                (nat[1], nat[0])
            };
            let (fill_main, fill_cross, min_main, max_main, min_cross, max_cross) = match child {
                LayoutNode::Leaf(leaf) => {
                    let (mm, mc) = if horizontal {
                        (leaf.size.width, leaf.size.height)
                    } else {
                        (leaf.size.height, leaf.size.width)
                    };
                    let (mn_m, mx_m, mn_c, mx_c) = if horizontal {
                        (
                            leaf.size.min_width,
                            leaf.size.max_width,
                            leaf.size.min_height,
                            leaf.size.max_height,
                        )
                    } else {
                        (
                            leaf.size.min_height,
                            leaf.size.max_height,
                            leaf.size.min_width,
                            leaf.size.max_width,
                        )
                    };
                    (
                        mm == SizeMode::Fill,
                        mc == SizeMode::Fill,
                        mn_m,
                        mx_m,
                        mn_c,
                        mx_c,
                    )
                }
                LayoutNode::Frame(_) => (false, false, None, None, None, None),
            };
            items.push(Item {
                idx: i,
                main_nat,
                cross_nat,
                fill_main,
                fill_cross,
                min_main,
                max_main,
                min_cross,
                max_cross,
                main_size: main_nat,
                cross_size: cross_nat,
            });
        }

        // Lines.
        let mut lines: Vec<Vec<usize>> = Vec::new();
        if al.wrap {
            let mut current: Vec<usize> = Vec::new();
            let mut used = 0.0f32;
            for (pos, item) in items.iter().enumerate() {
                let size = if item.fill_main {
                    item.min_main.unwrap_or(0.0)
                } else {
                    item.main_nat
                };
                let added = if current.is_empty() {
                    size
                } else {
                    al.gap + size
                };
                if !current.is_empty() && used + added > inner_main + 1e-6 {
                    lines.push(std::mem::take(&mut current));
                    used = size;
                } else {
                    used += added;
                }
                current.push(pos);
            }
            if !current.is_empty() {
                lines.push(current);
            }
        } else {
            lines.push((0..items.len()).collect());
        }
        if lines.is_empty() {
            lines.push(Vec::new());
        }

        let single = lines.len() <= 1;
        let mut cross_cursor = cross_start;
        for line in &lines {
            // Main-axis fill distribution (equal shares, one redistribution).
            let fills: Vec<usize> = line
                .iter()
                .copied()
                .filter(|&p| items[p].fill_main)
                .collect();
            if !fills.is_empty() {
                let nonfill: f32 = line
                    .iter()
                    .filter(|&&p| !items[p].fill_main)
                    .map(|&p| items[p].main_nat)
                    .sum();
                let gaps = al.gap * line.len().saturating_sub(1) as f32;
                let remaining = inner_main - nonfill - gaps;
                let mut sizes: Vec<f32> = items.iter().map(|it| it.main_size).collect();
                let mins: Vec<Option<f32>> = items.iter().map(|it| it.min_main).collect();
                let maxs: Vec<Option<f32>> = items.iter().map(|it| it.max_main).collect();
                distribute_auto(&mut sizes, &fills, remaining, &mins, &maxs);
                for &p in &fills {
                    items[p].main_size = sizes[p];
                }
            }
            // Cross sizes.
            let line_base = line
                .iter()
                .map(|&p| {
                    let it = &items[p];
                    if it.fill_cross && al.align_cross == CrossAlign::Stretch {
                        it.min_cross.unwrap_or(0.0)
                    } else {
                        it.cross_nat
                    }
                })
                .fold(0.0f32, f32::max);
            let span = if single { inner_cross } else { line_base };
            let mut actual_cross = 0.0f32;
            for &p in line {
                let it = &mut items[p];
                it.cross_size = if it.fill_cross && al.align_cross == CrossAlign::Stretch {
                    clamp_size(span, it.min_cross, it.max_cross)
                } else {
                    it.cross_nat
                };
                actual_cross = actual_cross.max(it.cross_size);
            }
            let mut main_pos = main_start;
            for &p in line {
                let it = &items[p];
                let off = match al.align_cross {
                    CrossAlign::Start | CrossAlign::Stretch => 0.0,
                    CrossAlign::Centre => (span - it.cross_size) / 2.0,
                    CrossAlign::End => span - it.cross_size,
                };
                let rect = if horizontal {
                    RectF {
                        x: main_pos,
                        y: cross_cursor + off,
                        width: it.main_size,
                        height: it.cross_size,
                    }
                } else {
                    RectF {
                        x: cross_cursor + off,
                        y: main_pos,
                        width: it.cross_size,
                        height: it.main_size,
                    }
                };
                out[it.idx] = Some(rect);
                main_pos += it.main_size + al.gap;
            }
            cross_cursor += actual_cross + al.gap;
        }

        Ok(out
            .into_iter()
            .map(|r| {
                r.unwrap_or(RectF {
                    x: assigned.x,
                    y: assigned.y,
                    width: 0.0,
                    height: 0.0,
                })
            })
            .collect())
    }

    fn grid_rects(
        &mut self,
        frame: &FrameNode,
        assigned: RectF,
        g: &GridSpec,
        padding: [f32; 4],
        depth: usize,
    ) -> Result<Vec<RectF>, PixlError> {
        let inner_w = (assigned.width - padding[0] - padding[2]).max(0.0);
        let inner_h = (assigned.height - padding[1] - padding[3]).max(0.0);
        let col_sizes = resolve_tracks(&g.columns, inner_w, g.gap[0]);
        let row_sizes = resolve_tracks(&g.rows, inner_h, g.gap[1]);
        let cells = self.grid_cells(frame, g)?;
        let mut out: Vec<RectF> = Vec::with_capacity(frame.children.len());
        for (i, child) in frame.children.iter().enumerate() {
            if let LayoutNode::Leaf(leaf) = child
                && matches!(leaf.placement, Placement::Absolute { .. })
            {
                out.push(self.absolute_rect(leaf, assigned, padding)?);
                continue;
            }
            let (col, row, cs, rs) = cells[i].unwrap_or((0, 0, 1, 1));
            let cell_x = assigned.x
                + padding[0]
                + col_sizes[..col].iter().sum::<f32>()
                + g.gap[0] * col as f32;
            let cell_y = assigned.y
                + padding[1]
                + row_sizes[..row].iter().sum::<f32>()
                + g.gap[1] * row as f32;
            let cell_w = col_sizes[col..col + cs].iter().sum::<f32>() + g.gap[0] * (cs - 1) as f32;
            let cell_h = row_sizes[row..row + rs].iter().sum::<f32>() + g.gap[1] * (rs - 1) as f32;
            let size = match child {
                LayoutNode::Leaf(leaf) => {
                    let hug = self.measure_leaf(leaf)?;
                    let w = match leaf.size.width {
                        SizeMode::Fixed(v) => v,
                        SizeMode::Hug => hug[0],
                        SizeMode::Fill => cell_w,
                    };
                    let h = match leaf.size.height {
                        SizeMode::Fixed(v) => v,
                        SizeMode::Hug => hug[1],
                        SizeMode::Fill => cell_h,
                    };
                    [
                        clamp_size(w, leaf.size.min_width, leaf.size.max_width)
                            .min(cell_w)
                            .max(0.0),
                        clamp_size(h, leaf.size.min_height, leaf.size.max_height)
                            .min(cell_h)
                            .max(0.0),
                    ]
                }
                LayoutNode::Frame(inner) => {
                    let (w, h) = self.frame_hug(inner, depth + 1)?;
                    [w.min(cell_w).max(0.0), h.min(cell_h).max(0.0)]
                }
            };
            out.push(RectF {
                x: cell_x,
                y: cell_y,
                width: size[0],
                height: size[1],
            });
        }
        Ok(out)
    }
}

fn apply_h(
    rel: f32,
    size: f32,
    old: f32,
    new: f32,
    c: ConstraintH,
    field: &str,
) -> Result<(f32, f32), PixlError> {
    let delta = new - old;
    Ok(match c {
        ConstraintH::Left => (rel, size),
        ConstraintH::Right => (rel + delta, size),
        ConstraintH::Centre => (rel + delta / 2.0, size),
        ConstraintH::Stretch => (rel, (size + delta).max(0.0)),
        ConstraintH::Scale => {
            if old == 0.0 {
                return Err(inv(
                    field,
                    "cannot scale from a frame width of 0 — state a positive old width",
                ));
            }
            let r = new / old;
            (rel * r, (size * r).max(0.0))
        }
    })
}

fn apply_v(
    rel: f32,
    size: f32,
    old: f32,
    new: f32,
    c: ConstraintV,
    field: &str,
) -> Result<(f32, f32), PixlError> {
    let delta = new - old;
    Ok(match c {
        ConstraintV::Top => (rel, size),
        ConstraintV::Bottom => (rel + delta, size),
        ConstraintV::Centre => (rel + delta / 2.0, size),
        ConstraintV::Stretch => (rel, (size + delta).max(0.0)),
        ConstraintV::Scale => {
            if old == 0.0 {
                return Err(inv(
                    field,
                    "cannot scale from a frame height of 0 — state a positive old height",
                ));
            }
            let r = new / old;
            (rel * r, (size * r).max(0.0))
        }
    })
}

fn distribute_auto(
    sizes: &mut [f32],
    fills: &[usize],
    remaining: f32,
    mins: &[Option<f32>],
    maxs: &[Option<f32>],
) {
    if fills.is_empty() {
        return;
    }
    let share = remaining / fills.len() as f32;
    let clamped = |v: f32, i: usize| clamp_size(v, mins[i], maxs[i]);
    let mut fixed_sum = 0.0f32;
    let mut open: Vec<usize> = Vec::new();
    for &p in fills {
        let want = share;
        let got = clamped(want, p);
        if (got - want).abs() > 1e-9 {
            sizes[p] = got;
            fixed_sum += got;
        } else {
            open.push(p);
        }
    }
    // One redistribution pass over the unclamped fills.
    if !open.is_empty() {
        let share2 = (remaining - fixed_sum) / open.len() as f32;
        for p in open {
            sizes[p] = clamped(share2, p);
        }
    }
}

fn grow_spans(
    placed: &[Option<GridCellPos>],
    naturals: &[[f32; 2]],
    content: &mut [f32],
    gap: f32,
    columns: bool,
) {
    for (i, cell) in placed.iter().enumerate() {
        let Some((col, row, cs, rs)) = *cell else {
            continue;
        };
        let (start, span, need) = if columns {
            (col, cs, naturals[i][0])
        } else {
            (row, rs, naturals[i][1])
        };
        if span < 2 {
            continue;
        }
        let have: f32 = content[start..start + span].iter().sum::<f32>() + gap * (span - 1) as f32;
        if need > have {
            let extra = (need - have) / span as f32;
            for v in content.iter_mut().skip(start).take(span) {
                *v += extra;
            }
        }
    }
}

fn resolve_tracks(tracks: &[GridTrack], inner: f32, gap: f32) -> Vec<f32> {
    let gaps = gap * tracks.len().saturating_sub(1) as f32;
    let mut out = vec![0.0f32; tracks.len()];
    let mut fixed_sum = 0.0f32;
    let mut flex_total = 0.0f32;
    for (i, t) in tracks.iter().enumerate() {
        match t {
            GridTrack::Fixed(v) => {
                out[i] = *v;
                fixed_sum += *v;
            }
            GridTrack::Percent(v) => {
                out[i] = inner * v / 100.0;
                fixed_sum += out[i];
            }
            GridTrack::Flex(v) => flex_total += *v,
        }
    }
    let remaining = (inner - gaps - fixed_sum).max(0.0);
    for (i, t) in tracks.iter().enumerate() {
        if let GridTrack::Flex(v) = t {
            out[i] = if flex_total > 0.0 {
                remaining * v / flex_total
            } else {
                0.0
            };
        }
    }
    out
}

// ── Public entry points ──────────────────────────────────────────────────────

fn finite_rect(r: RectF, what: &str) -> Result<(), PixlError> {
    finite(format_args!("{what}.x"), r.x)?;
    finite(format_args!("{what}.y"), r.y)?;
    for (v, name) in [(r.width, "width"), (r.height, "height")] {
        finite(format_args!("{what}.{name}"), v)?;
        if v <= 0.0 {
            return Err(inv(
                &format!("{what}.{name}"),
                format!("a frame's {name} must be greater than 0, got {v}"),
            ));
        }
    }
    Ok(())
}

fn has_frame(node: &LayoutNode, name: &str) -> bool {
    match node {
        LayoutNode::Frame(f) => f.name == name || f.children.iter().any(|c| has_frame(c, name)),
        LayoutNode::Leaf(_) => false,
    }
}

/// Solve `root` against the scene into canvas rectangles (see the module
/// docs). Pure: the graph is read, never written.
pub fn layout(
    scene: &LayoutScene<'_>,
    root: &LayoutNode,
    run: &LayoutRun,
) -> Result<LayoutReport, PixlError> {
    let mut overrides = HashMap::new();
    if let LayoutRun::Resize { frame, rect } = run {
        finite_rect(*rect, "run.rect")?;
        if !has_frame(root, frame) {
            return Err(inv(
                "run.frame",
                format!("no frame named '{frame}' in the layout tree — state a frame the tree has"),
            ));
        }
        overrides.insert(frame.clone(), *rect);
    }
    validate_node(root, "root", None, scene.view.graph(), &mut HashMap::new())?;
    let canvas = RectF::of(scene.canvas);
    let mut solver = Solver {
        scene,
        overrides: &overrides,
        rects: Vec::new(),
        geometry: HashMap::new(),
    };
    match root {
        LayoutNode::Frame(frame) => {
            let assigned = overrides.get(&frame.name).copied().unwrap_or(frame.rect);
            solver.solve_frame(frame, assigned, 0)?;
        }
        LayoutNode::Leaf(leaf) => {
            // A leaf root sits where its picture is (absolute: canvas origin
            // + offset); fill is the remaining canvas from there.
            let rect = match &leaf.placement {
                Placement::Absolute { .. } => solver.absolute_rect(leaf, canvas, [0.0; 4])?,
                Placement::Flow { .. } | Placement::Grid { .. } => {
                    let cur = solver.current_xy(leaf)?;
                    let hug = solver.measure_leaf(leaf)?;
                    let w = match leaf.size.width {
                        SizeMode::Fixed(v) => v,
                        SizeMode::Hug => hug[0],
                        SizeMode::Fill => (canvas.width - cur[0]).max(0.0),
                    };
                    let h = match leaf.size.height {
                        SizeMode::Fixed(v) => v,
                        SizeMode::Hug => hug[1],
                        SizeMode::Fill => (canvas.height - cur[1]).max(0.0),
                    };
                    RectF {
                        x: cur[0],
                        y: cur[1],
                        width: clamp_size(w, leaf.size.min_width, leaf.size.max_width),
                        height: clamp_size(h, leaf.size.min_height, leaf.size.max_height),
                    }
                }
            };
            solver.rects.push((LayoutKey::Leaf(leaf.node), rect));
        }
    }
    Ok(LayoutReport {
        rects: solver.rects,
    })
}

/// The edits that carry a solved layout into the graph: for every leaf, the
/// `scale` and `translate` of its `Transform3`; for every `Crop`-clipped
/// frame, the `Crop`'s `rect`. Everything is validated before any edit is
/// made, so the result is all of the layout or an error. Apply with
/// `apply_edits` (whose inverse undoes it).
pub fn layout_edits(
    graph: &Graph,
    resources: &Resources,
    root: &LayoutNode,
    canvas: Rect,
    at: Time,
    run: &LayoutRun,
) -> Result<Vec<Edit>, PixlError> {
    let view = GraphView::new(graph, resources);
    let scene = LayoutScene {
        view: &view,
        at,
        canvas,
    };
    let report = layout(&scene, root, run)?;
    let rect_of = |key: &LayoutKey| report.rects.iter().find(|(k, _)| k == key).map(|(_, r)| *r);
    let mut edits = Vec::new();
    fn walk(
        node: &LayoutNode,
        view: &GraphView,
        at: Time,
        rect_of: &dyn Fn(&LayoutKey) -> Option<RectF>,
        edits: &mut Vec<Edit>,
    ) -> Result<(), PixlError> {
        match node {
            LayoutNode::Leaf(leaf) => {
                let rect = rect_of(&LayoutKey::Leaf(leaf.node)).ok_or_else(|| {
                    inv("report.rects", format!("no rectangle for {}", leaf.node))
                })?;
                edits.extend(LeafGeometry::read(view, leaf.node, at, "node")?.place_edits(rect));
            }
            LayoutNode::Frame(frame) => {
                if let FrameClip::Crop(crop) = frame.clip {
                    let r = rect_of(&LayoutKey::Frame(frame.name.clone())).ok_or_else(|| {
                        inv(
                            "report.rects",
                            format!("no rectangle for frame '{}'", frame.name),
                        )
                    })?;
                    let clip = Rect::around(
                        f64::from(r.x).floor(),
                        f64::from(r.y).floor(),
                        f64::from(r.right()).ceil(),
                        f64::from(r.bottom()).ceil(),
                    );
                    edits.push(Edit::SetParam {
                        uid: crop,
                        path: "/rect".to_string(),
                        value: serde_json::to_value(clip)
                            .map_err(|e| inv("clip", e.to_string()))?,
                    });
                }
                for child in &frame.children {
                    walk(child, view, at, rect_of, edits)?;
                }
            }
        }
        Ok(())
    }
    walk(root, &view, at, &rect_of, &mut edits)?;
    Ok(edits)
}
