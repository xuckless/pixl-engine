//! Questions a host asks of a graph without rendering it: where a node's
//! picture is (bounds), what is under a point (hit testing), where a drag
//! should snap, and what rectangle an artboard is. Each is a pure function
//! of the graph, a time and a point or rectangle; extents come from the
//! executor's own plan (`plan::Run::extent`), so they are the extents a
//! render would use, including a node's reach through a `Subgraph`. No node
//! is asked its reach.
//!
//! A graph has no "layer" concept: the caller names the nodes that are
//! selectable layers (`layers`, bottom first, each a node whose output is
//! that layer's picture on the canvas). History, snapshots, recorded
//! actions and project files are the host's, not the engine's.

use std::sync::Arc;

use serde::{Deserialize, Serialize};

use crate::cancel::CancelToken;
use crate::error::PixlError;
use crate::graph::edit::{Edit, apply_edits};
use crate::graph::plan::Run;
use crate::graph::{
    Graph, Placement, Rect, RenderRequest, RenderSpan, Resources, Uid, Value, render,
};
use crate::limits::Limits;
use crate::par::Threads;
use crate::time::{Rational, Time};

/// An axis-aligned rectangle in canvas pixels, real-valued (the solvers'
/// working type; a render's rectangle is the integer [`Rect`]).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RectF {
    /// Left edge, in canvas pixels.
    pub x: f32,
    /// Top edge, in canvas pixels, downwards.
    pub y: f32,
    /// In canvas pixels.
    pub width: f32,
    /// In canvas pixels.
    pub height: f32,
}

impl RectF {
    /// The `x` of the right edge, in canvas pixels.
    pub fn right(&self) -> f32 {
        self.x + self.width
    }

    /// The `y` of the bottom edge, in canvas pixels.
    pub fn bottom(&self) -> f32 {
        self.y + self.height
    }

    fn contains(&self, x: f32, y: f32) -> bool {
        x >= self.x && x < self.right() && y >= self.y && y < self.bottom()
    }

    /// The pixel rectangle `r` covers.
    pub fn of(r: Rect) -> RectF {
        RectF {
            x: r.x as f32,
            y: r.y as f32,
            width: r.width as f32,
            height: r.height as f32,
        }
    }
}

/// A snap guide line in canvas pixels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum SnapLine {
    /// An upright line at this `x`.
    Vertical(f32),
    /// A level line at this `y`.
    Horizontal(f32),
}

/// A graph and its resources, held to answer extent questions. Building it
/// copies the graph once; each question then plans only what it needs.
pub struct GraphView {
    request: RenderRequest,
}

impl GraphView {
    /// A view of `graph`. `resources` are what its `Still`s, sources and
    /// plug-ins need to state their extents.
    pub fn new(graph: &Graph, resources: &Resources) -> GraphView {
        GraphView {
            request: RenderRequest {
                graph: graph.clone().into(),
                outputs: Vec::new(),
                at: Time::ZERO,
                span: RenderSpan::Instant,
                roi: None,
                scale: Rational { num: 1, den: 1 },
                placement: Placement::Cpu,
                threads: Threads::Scoped(1),
                limits: None,
                cancel: None,
                cache: None,
                resources: resources.clone(),
            },
        }
    }

    /// The graph the view was built from.
    pub fn graph(&self) -> &Graph {
        &self.request.graph
    }

    /// The rectangle `node` makes at `at`: `None` for a node with no
    /// extent (a parameter, a measurement). Refused by `node` when the graph
    /// has no such node; planning errors come back as the render's would.
    pub fn extent(&self, node: Uid, at: Time) -> Result<Option<Rect>, PixlError> {
        Run::new(&self.request, None)?.extent((node, at))
    }

    /// The value `node` makes at `at`, rendered whole (a measurement or a
    /// glyph run, which have no extent). Refused by `node` when the graph
    /// has no such node.
    pub fn value(&self, node: Uid, at: Time) -> Result<Value, PixlError> {
        const NAME: &str = "value";
        let (graph, _) = apply_edits(
            &self.request.graph,
            &[Edit::SetOutput {
                name: NAME.to_string(),
                from: Some(node),
            }],
        )?;
        let r = &self.request;
        let report = render(RenderRequest {
            graph: graph.into(),
            outputs: vec![NAME.to_string()],
            at,
            span: r.span,
            roi: r.roi,
            scale: r.scale,
            placement: r.placement.clone(),
            threads: r.threads.clone(),
            limits: r.limits,
            cancel: r.cancel.clone(),
            cache: None,
            resources: r.resources.clone(),
        })?;
        report
            .outputs
            .into_iter()
            .next()
            .map(|(_, v)| v)
            .ok_or_else(|| PixlError::invariant("node", "the render made no output"))
    }

    /// [`Self::extent`] for a node that must be a picture.
    pub fn bounds(&self, node: Uid, at: Time) -> Result<Rect, PixlError> {
        self.bounds_at(at)(node)
    }

    /// [`Self::bounds`] of one node after another at `at`, the graph checked
    /// once, when the first is asked.
    fn bounds_at(&self, at: Time) -> impl FnMut(Uid) -> Result<Rect, PixlError> + '_ {
        let mut run = None;
        move |node| {
            let run = match &mut run {
                Some(run) => run,
                None => run.insert(Run::new(&self.request, None)?),
            };
            run.extent((node, at))?.ok_or_else(|| {
                PixlError::invalid(
                    "node",
                    format!("{node} makes no picture, so it has no bounds"),
                )
            })
        }
    }
}

fn check_point(x: f32, y: f32) -> Result<(), PixlError> {
    if x.is_finite() && y.is_finite() {
        Ok(())
    } else {
        Err(PixlError::invalid(
            "point",
            format!("must be finite, got ({x}, {y})"),
        ))
    }
}

/// Bounds-only hit test: the topmost of `layers` (last wins) whose bounds at
/// `at` contain `(x, y)`. Approximate by name: a triangle's bounding-box
/// corner hits here and misses in [`hit_test_exact`].
pub fn hit_test_bounds(
    view: &GraphView,
    layers: &[Uid],
    at: Time,
    x: f32,
    y: f32,
) -> Result<Option<Uid>, PixlError> {
    check_point(x, y)?;
    let mut bounds = view.bounds_at(at);
    for &layer in layers.iter().rev() {
        if RectF::of(bounds(layer)?).contains(x, y) {
            return Ok(Some(layer));
        }
    }
    Ok(None)
}

/// What an exact hit test renders with.
pub struct HitRender {
    /// Threads for each render, `1..=1024`.
    pub threads: u32,
    /// The size cap for each render; `None` for none.
    pub limits: Option<Limits>,
    /// A token that stops the test between steps; `None` for none.
    pub cancel: Option<Arc<CancelToken>>,
}

/// Exact hit test: the candidates whose bounds contain the point, topmost
/// first; each is rendered at the one pixel under the point and hits when
/// its alpha there is above 0 (a picture with no alpha plane is opaque
/// inside its bounds). Cost: one 1 × 1 render per candidate tried. A point
/// outside every candidate's bounds misses without rendering.
pub fn hit_test_exact(
    view: &GraphView,
    layers: &[Uid],
    at: Time,
    x: f32,
    y: f32,
    with: &HitRender,
) -> Result<Option<Uid>, PixlError> {
    check_point(x, y)?;
    let pixel = Rect::new(x.floor() as i64, y.floor() as i64, 1, 1);
    let mut bounds = view.bounds_at(at);
    for &layer in layers.iter().rev() {
        if !RectF::of(bounds(layer)?).contains(x, y) {
            continue;
        }
        let (graph, _) = apply_edits(
            view.graph(),
            &[Edit::SetOutput {
                name: "hit".to_string(),
                from: Some(layer),
            }],
        )?;
        let report = render(RenderRequest {
            graph: graph.into(),
            outputs: vec!["hit".to_string()],
            at,
            span: RenderSpan::Instant,
            roi: Some(pixel),
            scale: Rational { num: 1, den: 1 },
            placement: Placement::Cpu,
            threads: Threads::Scoped(with.threads),
            limits: with.limits,
            cancel: with.cancel.clone(),
            cache: None,
            resources: view.request.resources.clone(),
        })?;
        let hit = match report.outputs.into_iter().next().map(|(_, v)| v) {
            Some(Value::Image(img)) => match &img.alpha {
                Some(a) => a.cpu()?.first().is_some_and(|&a| a > 0.0),
                None => true,
            },
            Some(_) | None => {
                return Err(PixlError::invalid(
                    "layers",
                    format!("{layer} does not make a picture"),
                ));
            }
        };
        if hit {
            return Ok(Some(layer));
        }
    }
    Ok(None)
}

/// Snap candidates: the canvas's edges and centre lines, plus those of every
/// layer's bounds at `at`.
pub fn snap_candidates(
    view: &GraphView,
    layers: &[Uid],
    at: Time,
    canvas: Rect,
) -> Result<Vec<SnapLine>, PixlError> {
    let mut rects = vec![RectF::of(canvas)];
    let mut bounds = view.bounds_at(at);
    for &layer in layers {
        rects.push(RectF::of(bounds(layer)?));
    }
    Ok(rects
        .into_iter()
        .flat_map(|r| {
            [
                SnapLine::Vertical(r.x),
                SnapLine::Vertical(r.x + r.width / 2.0),
                SnapLine::Vertical(r.right()),
                SnapLine::Horizontal(r.y),
                SnapLine::Horizontal(r.y + r.height / 2.0),
                SnapLine::Horizontal(r.bottom()),
            ]
        })
        .collect())
}

/// Move each coordinate of `point` to the nearest snap line on its axis
/// within `tolerance_px` (axes independent; a coordinate with no line in
/// range stays). Refused by `tolerance_px` when negative or not finite.
pub fn snap_point(
    lines: &[SnapLine],
    point: [f32; 2],
    tolerance_px: f32,
) -> Result<[f32; 2], PixlError> {
    if !tolerance_px.is_finite() || tolerance_px < 0.0 {
        return Err(PixlError::invalid(
            "tolerance_px",
            "must be finite and at least 0",
        ));
    }
    let nearest = |v: f32, pick: fn(&SnapLine) -> Option<f32>| {
        lines
            .iter()
            .filter_map(pick)
            .map(|c| ((c - v).abs(), c))
            .filter(|(d, _)| *d <= tolerance_px)
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(v, |(_, c)| c)
    };
    Ok([
        nearest(point[0], |l| match l {
            SnapLine::Vertical(c) => Some(*c),
            SnapLine::Horizontal(_) => None,
        }),
        nearest(point[1], |l| match l {
            SnapLine::Horizontal(c) => Some(*c),
            SnapLine::Vertical(_) => None,
        }),
    ])
}

/// An artboard as the render rectangle: `rect` rounded to whole pixels and
/// clamped to `canvas`. Set it as `RenderRequest::roi` to render just the
/// artboard. Refused by `rect` when it is not finite, has no area, or lies
/// entirely outside the canvas.
pub fn artboard_roi(canvas: Rect, rect: RectF) -> Result<Rect, PixlError> {
    let finite = [rect.x, rect.y, rect.width, rect.height]
        .iter()
        .all(|v| v.is_finite());
    if !finite || rect.width <= 0.0 || rect.height <= 0.0 {
        return Err(PixlError::invalid(
            "rect",
            "must be finite with a width and height above 0",
        ));
    }
    let cut = Rect::around(
        f64::from(rect.x).round(),
        f64::from(rect.y).round(),
        f64::from(rect.right()).round(),
        f64::from(rect.bottom()).round(),
    )
    .intersect(canvas);
    if cut.is_empty() {
        return Err(PixlError::invalid(
            "rect",
            "the artboard lies entirely outside the canvas",
        ));
    }
    Ok(cut)
}
