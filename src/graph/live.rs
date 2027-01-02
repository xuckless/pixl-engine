//! A stroke painted while it is drawn. [`LiveStroke`] is a checkpoint the
//! caller owns: each [`LiveStroke::stamp`] lays the new dabs onto the state
//! the ones before left and returns only the rectangle they changed, so the
//! cost of a dab is its own area and not the stroke's length.
//!
//! The pictures are the node's: whatever dabs went in and however they were
//! grouped, every pixel returned is, bit for bit, the pixel `PaintStrokes`,
//! `EraseStrokes`, `Smudge` or `Mixer` makes on the CPU with the same
//! strokes. [`LiveStroke::finish`] returns that node.
//!
//! Where the state is held is the caller's to state ([`LiveDevice`]). On a GPU
//! it is `f32`, held to the parity tolerance of those nodes' kernels, and a
//! stamp waits for nothing. To show a stroke through a graph, pin each
//! update's picture on the brush node ([`super::RenderCache::pin`]) and
//! render its rectangle: a picture on the graph's own device stays there.

use std::collections::HashMap;
use std::sync::Arc;

use super::nodes::document::erase_strokes::{EraseStrokes, erased};
use super::nodes::document::mixer::Mixer;
use super::nodes::document::paint_strokes::{PaintStrokes, painted};
use super::nodes::document::smudge::{Smudge, backdrop_rgb};
use super::nodes::document::{canvas_rect, image_of_rgba};
use super::nodes::planes::window_of;
use super::{ImageValue, NodeKind, Op, PlaneValue, Rect, copy_overlap};
use crate::cancel::{Cancel, CancelToken};
use crate::color::mask::{BrushStroke, BrushStrokes, Dab};
use crate::color::mask_stroke::{
    self, Bins, Brush, Placed, Segment, Stamp, Stroke, StrokePlan, TILE, check_cover,
};
use crate::document::{
    Laid, Pen, PenState, Pickup, PickupCanvas, PickupInit, RunCtx, check_dab_count, jittered,
    paint_plan, pen_dab, pickup_segments, segment_box, validate_dabs, validate_pen_states,
};
use crate::error::PixlError;
use crate::gpu::GpuSession;
use crate::gpu::live::{DeviceInk, Shows};
use crate::limits::{Cap, Limits};
use crate::par::{self, Threads};

/// The brush a live stroke is drawn with: the graph's own node, holding the
/// strokes already finished (there may be none), and the pictures its ports
/// take. Pictures must be on the CPU but for the eraser's backdrop, which may
/// lie on the session its stroke is drawn on.
#[derive(Debug, Clone)]
pub enum LiveBrush {
    /// Painting with `PaintStrokes`.
    Paint(PaintStrokes),
    /// Erasing with `EraseStrokes`.
    Erase {
        /// The eraser's node, with the strokes finished so far.
        node: EraseStrokes,
        /// The picture being erased from.
        backdrop: Arc<ImageValue>,
        /// Coverage, `0..=1`, scaling the erasure; `None` erases at full strength.
        mask: Option<Arc<PlaneValue>>,
    },
    /// The backdrop must cover the canvas.
    Smudge {
        /// The smudge node, with the strokes finished so far.
        node: Smudge,
        /// The picture whose colour is dragged.
        backdrop: Arc<ImageValue>,
    },
    /// The backdrop must cover the canvas.
    Mixer {
        /// The mixer brush's node, with the strokes finished so far.
        node: Mixer,
        /// The picture whose colour is picked up.
        backdrop: Arc<ImageValue>,
    },
}

impl LiveBrush {
    fn strokes(&self) -> &BrushStrokes {
        match self {
            LiveBrush::Paint(n) => &n.strokes,
            LiveBrush::Erase { node, .. } => &node.strokes,
            LiveBrush::Smudge { node, .. } => &node.strokes,
            LiveBrush::Mixer { node, .. } => &node.strokes,
        }
    }

    fn canvas(&self) -> [u32; 2] {
        match self {
            LiveBrush::Paint(n) => n.canvas,
            LiveBrush::Erase { node, .. } => node.canvas,
            LiveBrush::Smudge { node, .. } => node.canvas,
            LiveBrush::Mixer { node, .. } => node.canvas,
        }
    }

    /// Whether each dab comes with a pen's state.
    fn takes_pen(&self) -> bool {
        match self {
            LiveBrush::Paint(n) => matches!(n.pen, Pen::Stated { .. }),
            LiveBrush::Erase { .. } | LiveBrush::Smudge { .. } | LiveBrush::Mixer { .. } => false,
        }
    }

    /// The node with one more stroke.
    fn with(self, stroke: BrushStroke, pens: Vec<PenState>) -> NodeKind {
        match self {
            LiveBrush::Paint(mut n) => {
                n.strokes.strokes.push(stroke);
                if let Pen::Stated { states, .. } = &mut n.pen {
                    states.push(pens);
                }
                NodeKind::PaintStrokes(n)
            }
            LiveBrush::Erase { mut node, .. } => {
                node.strokes.strokes.push(stroke);
                NodeKind::EraseStrokes(node)
            }
            LiveBrush::Smudge { mut node, .. } => {
                node.strokes.strokes.push(stroke);
                NodeKind::Smudge(node)
            }
            LiveBrush::Mixer { mut node, .. } => {
                node.strokes.strokes.push(stroke);
                NodeKind::Mixer(node)
            }
        }
    }
}

/// Where a live stroke's state is held and its dabs are laid down.
#[derive(Debug, Clone)]
pub enum LiveDevice {
    /// The oracle, bit for bit.
    Cpu,
    /// Pictures come back as `Pixels::Gpu` on this session's device. The
    /// eraser's backdrop may lie there too; a brush that picks its colour up
    /// still reads its backdrop on the CPU.
    Gpu(Arc<GpuSession>),
}

/// What the last dabs changed.
#[derive(Debug, Clone)]
pub struct LiveUpdate {
    /// Canvas pixels; empty when the dabs reach none.
    pub dirty: Rect,
    /// The node's picture on `dirty`.
    pub image: ImageValue,
}

/// The state of a stroke being drawn. Its memory grows with the area the
/// stroke touches: 16 bytes a pixel, by tiles of 64, on the CPU; 8 (16 for a
/// brush that drags) by pages of 256 on a device, plus an uploaded backdrop.
pub struct LiveStroke {
    brush: LiveBrush,
    softness: f32,
    flow: f32,
    dabs: Vec<Dab>,
    pens: Vec<PenState>,
    placed: Vec<Placed>,
    ink: Ink,
    /// The state on a device; `None` holds it in `ink`'s tiles.
    device: Option<DeviceInk>,
}

/// What a refused stamp puts back.
struct Mark {
    dabs: usize,
    /// The first dab as it was: a second turns it.
    first: Option<Placed>,
    ink: InkMark,
}

#[derive(Clone, Copy)]
enum InkMark {
    Cover {
        cover: f64,
        lone: Option<Segment>,
    },
    Drag {
        carried: Option<Pickup>,
        lone: Option<Laid>,
    },
}

/// What the brush leaves behind it.
enum Ink {
    Cover(Cover),
    Drag(Drag),
}

/// A picture held in tiles of the canvas, each made when it is first read.
type Tiles<T> = HashMap<(u32, u32), T>;

/// Run `f` over every tile `rect` meets, on `threads`: it gets the pixels
/// the tile holds, the tile and the part of `rect` in it, and returns that
/// part (`ch` samples a pixel). Those parts together, on `rect`.
fn over_tiles<T: Send + 'static>(
    tiles: &mut Tiles<T>,
    canvas: Rect,
    rect: Rect,
    ch: usize,
    threads: &Threads,
    fresh: impl Fn(Rect) -> T + Sync,
    f: impl Fn(Rect, &mut T, Rect) -> Vec<f32> + Sync,
) -> Vec<f32> {
    let mut out = vec![0.0f32; rect.pixels() * ch];
    if rect.is_empty() {
        return out;
    }
    let side = i64::from(TILE);
    let mut held: Vec<((u32, u32), Option<T>)> = Vec::new();
    for ty in rect.y / side..=(rect.bottom() - 1) / side {
        for tx in rect.x / side..=(rect.right() - 1) / side {
            let key = (tx as u32, ty as u32);
            held.push((key, tiles.remove(&key)));
        }
    }
    let parts = par::map_runs_min(&mut held, 1, 1, threads, |_, run| {
        run.iter_mut()
            .map(|((tx, ty), tile)| {
                let area = Rect::new(i64::from(*tx) * side, i64::from(*ty) * side, TILE, TILE)
                    .intersect(canvas);
                let part = area.intersect(rect);
                (part, f(area, tile.get_or_insert_with(|| fresh(area)), part))
            })
            .collect::<Vec<_>>()
    });
    for (part, samples) in parts.iter().flatten() {
        copy_overlap(samples, *part, &mut out, rect, ch);
    }
    tiles.extend(held.into_iter().filter_map(|(k, t)| t.map(|t| (k, t))));
    out
}

/// Where pixel `(x, y)` lies in samples on `area`.
fn index(area: Rect, x: i64, y: i64) -> usize {
    (y - area.y) as usize * area.width as usize + (x - area.x) as usize
}

/// Paint's and the eraser's coverage.
struct Cover {
    earlier: StrokePlan,
    bins: Bins,
    /// The segments' boxes so far, in frames.
    cover: f64,
    softness: f64,
    flow: f64,
    /// The stroke's one dab, until the second replaces it by a segment.
    lone: Option<Segment>,
    tiles: Tiles<CoverTile>,
}

struct CoverTile {
    /// The finished strokes' screen.
    before: Vec<f64>,
    /// The most any segment of this stroke covers.
    best: Vec<f64>,
}

impl Cover {
    /// `new` laid down; the coverage on `rect`.
    fn run(&mut self, new: &[Segment], canvas: Rect, rect: Rect, threads: &Threads) -> Vec<f32> {
        let (earlier, bins) = (&self.earlier, &self.bins);
        let (softness, flow, lone) = (self.softness, self.flow, self.lone);
        let stamp = earlier.stamp();
        let fresh = |area: Rect| {
            let mut before = Vec::with_capacity(area.pixels());
            for y in area.y..area.bottom() {
                for x in area.x..area.right() {
                    let pairs = bins.pairs_at(x as usize, y as usize);
                    before.push(earlier.screen(pairs, x as f64 + 0.5, y as f64 + 0.5));
                }
            }
            CoverTile {
                best: vec![0.0; before.len()],
                before,
            }
        };
        over_tiles(
            &mut self.tiles,
            canvas,
            rect,
            1,
            threads,
            fresh,
            |area, tile, part| {
                for segment in new {
                    let b = segment_box(segment, stamp, area);
                    for y in b.y..b.bottom() {
                        for x in b.x..b.right() {
                            let best = &mut tile.best[index(area, x, y)];
                            *best = best.max(segment.at(
                                x as f64 + 0.5,
                                y as f64 + 0.5,
                                softness,
                                stamp,
                            ));
                        }
                    }
                }
                let mut samples = Vec::with_capacity(part.pixels());
                for y in part.y..part.bottom() {
                    for x in part.x..part.right() {
                        let k = index(area, x, y);
                        let best = lone.map_or(tile.best[k], |s| {
                            s.at(x as f64 + 0.5, y as f64 + 0.5, softness, stamp)
                        });
                        let mut m = tile.before[k];
                        m += flow * best * (1.0 - m);
                        samples.push(m.clamp(0.0, 1.0) as f32);
                    }
                }
                samples
            },
        )
    }
}

/// `laid` as strokes of one segment each, and their colours.
fn dragged(laid: &[Laid], canvas: Rect) -> (StrokePlan, Vec<[f32; 3]>) {
    let strokes = laid
        .iter()
        .map(|l| Stroke {
            flow: l.flow,
            softness: l.softness,
            segments: vec![l.segment],
        })
        .collect();
    let stamp = Arc::new(Stamp::Round);
    (
        StrokePlan::of(stamp, strokes, laid.len(), canvas.width, canvas.height),
        laid.iter().map(|l| l.colour).collect(),
    )
}

/// Smudge's and the mixer's dragged paint.
struct Drag {
    earlier: Vec<Laid>,
    /// The colour the stroke starts with and how fast it changes.
    init: PickupInit,
    rate: f32,
    /// What it carries past its last segment; `None` before the first.
    carried: Option<Pickup>,
    backdrop: Vec<f32>,
    backdrop_rect: Rect,
    softness: f64,
    flow: f64,
    /// As [`Cover::lone`].
    lone: Option<Laid>,
    /// Straight RGBA.
    tiles: Tiles<Vec<f32>>,
}

impl Drag {
    /// `new` with the colours it lays down, and what is carried past it.
    fn lay(&self, new: &[Segment], start: (f64, f64), canvas: Rect) -> (Vec<Laid>, Pickup) {
        let canvas = PickupCanvas {
            width: canvas.width,
            height: canvas.height,
            backdrop: &self.backdrop,
            rect: self.backdrop_rect,
        };
        let mut pickup = self
            .carried
            .unwrap_or_else(|| Pickup::start(self.init, self.rate, start, canvas));
        let laid = new
            .iter()
            .map(|segment| {
                let laid = Laid {
                    segment: *segment,
                    colour: pickup.colour,
                    flow: self.flow,
                    softness: self.softness,
                };
                pickup.pass(segment, canvas);
                laid
            })
            .collect();
        (laid, pickup)
    }

    /// `new` laid down; straight RGBA on `rect`.
    fn run(&mut self, new: &[Laid], canvas: Rect, rect: Rect, threads: &Threads) -> Vec<f32> {
        let (earlier, lone) = (&self.earlier, self.lone);
        let fresh = |area: Rect| {
            let mut data = vec![0.0f32; area.pixels() * 4];
            for laid in earlier {
                laid.lay(&mut data, area);
            }
            data
        };
        over_tiles(
            &mut self.tiles,
            canvas,
            rect,
            4,
            threads,
            fresh,
            |area, tile, part| {
                for laid in new {
                    laid.lay(tile, area);
                }
                let mut samples = vec![0.0f32; part.pixels() * 4];
                copy_overlap(tile, area, &mut samples, part, 4);
                if let Some(laid) = lone {
                    laid.lay(&mut samples, part);
                }
                samples
            },
        )
    }
}

impl LiveStroke {
    /// A stroke with no dab yet, over what `brush` holds. `softness` and
    /// `flow` are the stroke's ([`BrushStroke`]). The node is refused as a
    /// render refuses it, by its own fields; the canvas is held to `limits`
    /// by `canvas`; a backdrop that does not cover what is read by
    /// `backdrop`; finished strokes past what a GPU's word counts by `brush`.
    pub fn begin(
        brush: LiveBrush,
        softness: f32,
        flow: f32,
        on: &LiveDevice,
        limits: Option<&Limits>,
        threads: &Threads,
    ) -> Result<LiveStroke, PixlError> {
        threads.validate("threads")?;
        // Checked with a dab in it: a node with no stroke is refused.
        let dab = Dab {
            x: 0.5,
            y: 0.5,
            radius: 0.5,
            pressure: 1.0,
        };
        let pen = PenState {
            tilt_degrees: 0.0,
            azimuth_degrees: 0.0,
            rotation_degrees: 0.0,
            speed: 0.0,
        };
        let stroke = BrushStroke {
            dabs: vec![dab],
            softness,
            flow,
        };
        match brush.clone().with(stroke, vec![pen]) {
            NodeKind::PaintStrokes(n) => n.validate()?,
            NodeKind::EraseStrokes(n) => n.validate()?,
            NodeKind::Smudge(n) => n.validate()?,
            NodeKind::Mixer(n) => n.validate()?,
            other => {
                return Err(PixlError::invariant(
                    "brush",
                    format!("{} is no brush", other.name()),
                ));
            }
        }
        let [width, height] = brush.canvas();
        let cap = Cap::new(limits, "canvas");
        cap.check(u64::from(width), u64::from(height))?;
        let canvas = canvas_rect([width, height]);
        let cover = |earlier: StrokePlan| {
            Ink::Cover(Cover {
                bins: earlier.bins(&window_of(canvas, canvas)),
                cover: earlier.cover(),
                earlier,
                softness: f64::from(softness),
                flow: f64::from(flow),
                lone: None,
                tiles: Tiles::new(),
            })
        };
        let drag = |strokes: &BrushStrokes,
                    init: PickupInit,
                    rate: f32,
                    backdrop: &Arc<ImageValue>|
         -> Result<Ink, PixlError> {
            if backdrop.rect.intersect(canvas) != canvas {
                return Err(PixlError::invalid(
                    "backdrop",
                    format!(
                        "must cover the {width} × {height} canvas: the brush picks its colour up anywhere on it"
                    ),
                ));
            }
            let (backdrop, backdrop_rect) = backdrop_rgb(backdrop)?;
            let earlier = pickup_segments(
                strokes,
                init,
                rate,
                PickupCanvas {
                    width,
                    height,
                    backdrop: &backdrop,
                    rect: backdrop_rect,
                },
            );
            Ok(Ink::Drag(Drag {
                earlier,
                init,
                rate,
                carried: None,
                backdrop: backdrop.into_owned(),
                backdrop_rect,
                softness: f64::from(softness),
                flow: f64::from(flow),
                lone: None,
                tiles: Tiles::new(),
            }))
        };
        let ink = match &brush {
            LiveBrush::Paint(n) => cover(paint_plan(
                &n.strokes,
                &n.pen,
                &n.dynamics,
                &n.tip,
                &RunCtx {
                    threads: threads.workers(),
                    cap,
                    width,
                    height,
                    rect: None,
                    cache: None,
                },
            )?),
            LiveBrush::Erase { node, backdrop, .. } => {
                match on {
                    LiveDevice::Cpu => backdrop.rgb.cpu().map(drop)?,
                    LiveDevice::Gpu(_) => {}
                }
                cover(mask_stroke::plan(
                    &node.strokes,
                    "strokes",
                    width,
                    height,
                    Brush::ROUND,
                )?)
            }
            LiveBrush::Smudge { node, backdrop } => {
                drag(&node.strokes, PickupInit::Backdrop, node.strength, backdrop)?
            }
            LiveBrush::Mixer { node, backdrop } => drag(
                &node.strokes,
                PickupInit::Colour(node.colour),
                node.mix_strength,
                backdrop,
            )?,
        };
        let device = match on {
            LiveDevice::Cpu => None,
            LiveDevice::Gpu(session) => {
                let shows = match &brush {
                    LiveBrush::Paint(n) => Shows::Paint { colour: n.colour },
                    LiveBrush::Erase {
                        node,
                        backdrop,
                        mask,
                    } => Shows::Erase {
                        opacity: node.opacity,
                        backdrop: backdrop.clone(),
                        mask: mask.clone(),
                    },
                    LiveBrush::Smudge { .. } | LiveBrush::Mixer { .. } => Shows::Drag,
                };
                let size = [width, height];
                Some(match &ink {
                    Ink::Cover(c) => DeviceInk::new(session, size, shows, (&c.earlier, &[]))?,
                    Ink::Drag(d) => {
                        let (plan, colours) = dragged(&d.earlier, canvas);
                        DeviceInk::new(session, size, shows, (&plan, &colours))?
                    }
                })
            }
        };
        Ok(LiveStroke {
            brush,
            softness,
            flow,
            dabs: Vec::new(),
            pens: Vec::new(),
            placed: Vec::new(),
            ink,
            device,
        })
    }

    fn mark(&self) -> Mark {
        Mark {
            dabs: self.dabs.len(),
            first: self.placed.first().copied(),
            ink: match &self.ink {
                Ink::Cover(c) => InkMark::Cover {
                    cover: c.cover,
                    lone: c.lone,
                },
                Ink::Drag(d) => InkMark::Drag {
                    carried: d.carried,
                    lone: d.lone,
                },
            },
        }
    }

    /// As it was at `mark`, one stamp ago.
    fn put_back(&mut self, mark: Mark) {
        self.dabs.truncate(mark.dabs);
        self.pens.truncate(mark.dabs);
        self.placed.truncate(mark.dabs);
        if let (Some(held), Some(first)) = (self.placed.first_mut(), mark.first) {
            *held = first;
        }
        match (&mut self.ink, mark.ink) {
            (Ink::Cover(c), InkMark::Cover { cover, lone }) => {
                c.cover = cover;
                c.lone = lone;
            }
            (Ink::Drag(d), InkMark::Drag { carried, lone }) => {
                d.carried = carried;
                d.lone = lone;
            }
            // A stroke's ink never changes its kind.
            (Ink::Cover(_), InkMark::Drag { .. }) | (Ink::Drag(_), InkMark::Cover { .. }) => {}
        }
    }

    /// Lay the next dabs down, in order, any number at once. `pens` holds
    /// one state a dab when the brush's pen is `Stated` and is empty
    /// otherwise (refused by `stroke.pens`). Dabs are refused by
    /// `stroke.dabs[j]`, too many of them by `stroke.dabs`, and strokes that
    /// cover too much by `stroke.strokes`; a refused or cancelled call leaves
    /// the stroke as it was. The second dab also changes the first one's
    /// rectangle: one dab is a dot, two are a line between them.
    pub fn stamp(
        &mut self,
        dabs: &[Dab],
        pens: &[PenState],
        threads: &Threads,
        cancel: Option<&Arc<CancelToken>>,
    ) -> Result<LiveUpdate, PixlError> {
        threads.validate("threads")?;
        validate_dabs(dabs, "stroke")?;
        let states = if self.brush.takes_pen() {
            dabs.len()
        } else {
            0
        };
        validate_pen_states(pens, states, "stroke.pens")?;
        let held = self.dabs.len();
        let finished: usize = self
            .brush
            .strokes()
            .strokes
            .iter()
            .map(|s| s.dabs.len())
            .sum();
        check_dab_count(finished + held + dabs.len(), "stroke.dabs")?;
        Cancel::of(cancel).check("stroke")?;
        if dabs.is_empty() {
            return self.update(Rect::new(0, 0, 0, 0), &[], held, threads);
        }
        let mark = self.mark();
        self.dabs.extend_from_slice(dabs);
        self.pens.extend_from_slice(pens);
        // The first dab faces the second under `TipTurn::Travel`.
        let from = if held < 2 { 0 } else { held };
        let fresh: Vec<Placed> = (from..self.dabs.len())
            .map(|k| self.place(k, finished))
            .collect();
        let canvas = canvas_rect(self.brush.canvas());
        let at = |k: usize| match k.checked_sub(from) {
            Some(new) => &fresh[new],
            None => &self.placed[k],
        };
        let stamp: &Stamp = match &self.ink {
            Ink::Cover(c) => c.earlier.stamp(),
            Ink::Drag(_) => &Stamp::Round,
        };
        let new: Vec<Segment> = stamp
            .pairs(held, self.dabs.len())
            .into_iter()
            .map(|(i, j)| Segment::between(at(i), at(j)))
            .collect();
        let (lone, base) = match &self.ink {
            Ink::Cover(c) => (c.lone, c.cover),
            Ink::Drag(d) => (d.lone.map(|l| l.segment), 0.0),
        };
        let dirty = new
            .iter()
            .chain(&lone)
            .map(|s| segment_box(s, stamp, canvas))
            .fold(Rect::new(0, 0, 0, 0), Rect::union);
        let cover = new
            .iter()
            .fold(base, |sum, s| sum + s.area() / canvas.pixels() as f64);
        match &mut self.ink {
            Ink::Cover(c) => {
                if let Err(e) = check_cover(cover, "stroke") {
                    self.put_back(mark);
                    return Err(e);
                }
                if self.dabs.len() > 1 {
                    c.cover = cover;
                }
            }
            Ink::Drag(_) => {}
        }
        self.placed.truncate(from);
        self.placed.extend(fresh);
        let update = self.update(dirty, &new, held, threads);
        if update.is_err() {
            self.put_back(mark);
        }
        update
    }

    /// Dab `k` where the pen and the dynamics put it, `finished` dabs into
    /// the node's.
    fn place(&self, k: usize, finished: usize) -> Placed {
        let [width, height] = self.brush.canvas();
        let (dab, turn) = match &self.brush {
            LiveBrush::Paint(n) => {
                let pen = match &n.pen {
                    Pen::Unstated => None,
                    Pen::Stated { response, .. } => Some((self.pens[k], *response)),
                };
                let (dab, turn) =
                    pen_dab(&self.dabs, k, &pen, n.tip.angle_degrees(), (width, height));
                let index = (finished + k) as u64;
                (jittered(&dab, index, &n.dynamics, width, height), turn)
            }
            LiveBrush::Erase { .. } | LiveBrush::Smudge { .. } | LiveBrush::Mixer { .. } => {
                (self.dabs[k], [1.0, 0.0])
            }
        };
        Placed::of(&dab, turn, width, height)
    }

    /// `new` segments laid onto the state (one dab alone is held beside it),
    /// and the node's picture on `dirty`.
    fn update(
        &mut self,
        dirty: Rect,
        new: &[Segment],
        held: usize,
        threads: &Threads,
    ) -> Result<LiveUpdate, PixlError> {
        let canvas = canvas_rect(self.brush.canvas());
        let alone = self.dabs.len() == 1;
        let mut laid = Vec::new();
        if held < self.dabs.len() {
            match &mut self.ink {
                Ink::Cover(c) => c.lone = new.first().copied().filter(|_| alone),
                Ink::Drag(d) => {
                    let (all, carried) = d.lay(new, self.placed[0].at, canvas);
                    d.lone = all.first().copied().filter(|_| alone);
                    if !alone {
                        d.carried = Some(carried);
                        laid = all;
                    }
                }
            }
        }
        if let Some(device) = &mut self.device {
            let flow = self.flow;
            let image = match &self.ink {
                _ if dirty.is_empty() => image_of_rgba(&[], dirty, threads),
                Ink::Cover(c) => {
                    let segments = c.lone.map_or_else(|| new.to_vec(), |s| vec![s]);
                    let plan = StrokePlan::of(
                        c.earlier.stamp().clone(),
                        vec![Stroke {
                            flow: c.flow,
                            softness: c.softness,
                            segments,
                        }],
                        self.dabs.len() - held,
                        canvas.width,
                        canvas.height,
                    );
                    device.lay((&plan, &[]), flow, c.lone.is_none(), dirty)?
                }
                Ink::Drag(d) => {
                    let lone = d.lone.as_slice();
                    let (plan, colours) =
                        dragged(if lone.is_empty() { &laid } else { lone }, canvas);
                    device.lay((&plan, &colours), flow, lone.is_empty(), dirty)?
                }
            };
            return Ok(LiveUpdate { dirty, image });
        }
        let samples = match &mut self.ink {
            Ink::Cover(c) => c.run(if alone { &[] } else { new }, canvas, dirty, threads),
            Ink::Drag(d) => d.run(&laid, canvas, dirty, threads),
        };
        let image = match &self.brush {
            LiveBrush::Paint(n) => painted(n.colour, samples, dirty),
            LiveBrush::Erase {
                node,
                backdrop,
                mask,
            } => erased(backdrop, &samples, node.opacity, mask.as_ref(), dirty)?,
            LiveBrush::Smudge { .. } | LiveBrush::Mixer { .. } => {
                image_of_rgba(&samples, dirty, threads)
            }
        };
        Ok(LiveUpdate { dirty, image })
    }

    /// The node's picture on `rect` cut to the canvas, as it stands.
    pub fn image(&mut self, rect: Rect, threads: &Threads) -> Result<ImageValue, PixlError> {
        threads.validate("threads")?;
        let rect = rect.intersect(canvas_rect(self.brush.canvas()));
        let held = self.dabs.len();
        Ok(self.update(rect, &[], held, threads)?.image)
    }

    /// The node with this stroke after the finished ones: what an
    /// [`super::Edit`] puts in the graph. A stroke with no dab is one a
    /// render refuses.
    pub fn finish(self) -> NodeKind {
        self.brush.with(
            BrushStroke {
                dabs: self.dabs,
                softness: self.softness,
                flow: self.flow,
            },
            self.pens,
        )
    }
}
