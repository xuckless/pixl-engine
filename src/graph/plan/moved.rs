//! A scroll or an edit: a picture left on the device starts from the last view
//! of it. What both show is copied there and only the rest is rendered, which
//! the region contract makes the same bits as the whole: of a scroll the strips
//! the new view shows beside the last, of an edit the rectangle outside which
//! the two are the same ([`super::changed`]). A `GpuView` keeps the view
//! itself, as a texture of the window's pixels, and is told here what to draw
//! of it.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

use super::changed::{NOTHING, Side, carried};
use super::{At, Done, Run, part_or_pixel};
use crate::error::PixlError;
use crate::gpu::GpuSession;
use crate::gpu::exec::{Resident, Slot, moved};
use crate::gpu::spec::ParityClass;
use crate::graph::cache::{Said, Verdict};
use crate::graph::render::{NodeDevice, NodeReport, RegionReport, RenderRequest, RenderSpan};
use crate::graph::{NodeKey, Rect, RenderCache};
use crate::time::{Rational, Time};

/// The most nodes in a picture's plan for an edit of it to be compared. Each
/// node is two shared handles kept a frame, and each changed one a bisection of
/// some fifty reaches for every reader above it: past this a long chain would
/// cost the host milliseconds, as much as it saves.
pub(super) const EDIT_NODES: usize = 256;

/// The one view a cache holds of a node's picture: under `at`, that the
/// picture `of` (its still key: everything but rectangles) was last left under
/// `output`.
pub(super) struct View {
    pub(super) at: NodeKey,
    pub(super) of: NodeKey,
    pub(super) output: NodeKey,
    /// `None` past [`EDIT_NODES`].
    pub(super) last: Option<Last>,
}

/// What an edit is compared by: a render's plan, its picture's place in it, and
/// the request's time, span and scale.
pub(super) struct Last {
    pub(super) side: Side,
    pub(super) root: usize,
    pub(super) when: (Time, RenderSpan, Rational),
}

/// Whose view of its picture a render starts from and leaves.
pub(crate) enum Viewing<'h> {
    /// The cache's.
    Cache,
    /// Nobody's: the render is a strip of a picture, and the picture is not kept.
    Strip,
    /// A `GpuView`'s: the parts of its window that differ are rendered, and
    /// the picture is not kept.
    Host(&'h mut Host),
}

/// A `GpuView`'s side of a render, whose `roi` is its window.
#[cfg_attr(not(feature = "gpu"), allow(dead_code))]
pub(crate) struct Host {
    /// In: what the view shows. Out: what it shows once the parts are laid;
    /// `None` where nothing can be compared with it.
    pub(crate) held: Option<Held>,
    /// Whether the signal's noise is of the corner of what is written.
    pub(crate) dithers: bool,
    /// Out: what of the window the render made.
    pub(crate) drawn: Redrawn,
}

/// What a `GpuView` shows: its picture's plan, and its window.
pub(crate) struct Held {
    pub(super) view: Arc<View>,
    pub(crate) window: Rect,
}

/// What a `GpuView` drew of its window, in canvas pixels.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize)]
pub enum Redrawn {
    /// Nothing differs: the picture held is shown again.
    Same,
    /// Another corner: what both windows show is copied, then these are drawn.
    Moved {
        /// What the new window shows beside the last.
        strips: Vec<Rect>,
        /// Where what both show differs, if it does.
        changed: Option<Rect>,
    },
    /// The same window, drawn where the two pictures differ.
    Changed(Rect),
    /// All of the window.
    Whole,
}

impl Redrawn {
    /// The rectangles of `window` it draws; none overlaps another.
    pub(crate) fn parts(&self, window: Rect) -> Vec<Rect> {
        match self {
            Redrawn::Same => Vec::new(),
            Redrawn::Moved { strips, changed } => strips.iter().chain(changed).copied().collect(),
            Redrawn::Changed(rect) => vec![*rect],
            Redrawn::Whole => vec![window],
        }
    }
}

impl Held {
    /// What a view that shows `was` draws to show this: all of it where the
    /// two cannot be compared, or differ in more than half of the window.
    pub(super) fn since(
        &self,
        was: &Held,
        req: &RenderRequest,
        carry: impl FnMut(usize, usize, Rect) -> Rect,
    ) -> Redrawn {
        let (window, shown) = (self.window, was.window);
        let (Some(strips), Some(differs)) = (
            beside(shown, window),
            self.view.differs(&was.view, req, carry),
        ) else {
            return Redrawn::Whole;
        };
        let changed = differs.intersect(shown.intersect(window));
        let strips: Vec<Rect> = strips.into_iter().filter(|s| !s.is_empty()).collect();
        let drawn = strips.iter().map(|s| s.pixels()).sum::<usize>() + changed.pixels();
        if drawn * 2 > window.pixels() {
            return Redrawn::Whole;
        }
        let changed = Some(changed).filter(|c| !c.is_empty());
        match (window == shown, changed) {
            (true, None) => Redrawn::Same,
            (true, Some(rect)) => Redrawn::Changed(rect),
            (false, changed) => Redrawn::Moved { strips, changed },
        }
    }
}

/// What a picture starts from.
pub(super) struct Start {
    held: Resident,
    /// What the cache has it under.
    output: NodeKey,
    said: Said,
    made: Made,
}

/// What is rendered beside the copy.
enum Made {
    /// A scroll: what the new view shows above, below, left and right of what
    /// both do, at most two of them not empty.
    Beside([Rect; 4]),
    /// An edit of the same view: where it can differ, one pixel where nowhere
    /// (the new render still says what the picture is).
    But(Rect),
}

/// What of `outer` lies above, below, left and right of `inner`, which is a
/// part of it or empty.
pub(crate) fn around(outer: Rect, inner: Rect) -> [Rect; 4] {
    if inner.is_empty() {
        return [outer, NOTHING, NOTHING, NOTHING];
    }
    [
        Rect::span(outer.x, outer.y, outer.right(), inner.y),
        Rect::span(outer.x, inner.bottom(), outer.right(), outer.bottom()),
        Rect::span(outer.x, inner.y, inner.x, inner.bottom()),
        Rect::span(inner.right(), inner.y, outer.right(), inner.bottom()),
    ]
}

/// What `asked` shows beside `held`, where that covers at least half of it and
/// leaves at most two strips.
fn beside(held: Rect, asked: Rect) -> Option<[Rect; 4]> {
    let both = held.intersect(asked);
    if both.is_empty() || both.pixels() * 2 < asked.pixels() {
        return None;
    }
    let shown = around(asked, both);
    (shown.iter().filter(|s| !s.is_empty()).count() <= 2).then_some(shown)
}

impl View {
    fn held(&self, cache: &RenderCache) -> Option<Arc<View>> {
        cache.state(&self.at)?.downcast::<View>().ok()
    }

    /// Where this picture can differ from `was`'s, in canvas pixels; `None`:
    /// anywhere. `carry` is [`carried`]'s, over this render's plan.
    fn differs(
        &self,
        was: &View,
        req: &RenderRequest,
        carry: impl FnMut(usize, usize, Rect) -> Rect,
    ) -> Option<Rect> {
        if self.of == was.of {
            return Some(NOTHING);
        }
        let (now, then) = (self.last.as_ref()?, was.last.as_ref()?);
        (now.when == then.when).then(|| {
            let roots = (now.root, then.root);
            let differs = &mut HashMap::new();
            carried(&now.side, &then.side, roots, req, differs, carry)
        })
    }

    /// The last view, where it lies on `session` and this one can start from
    /// it: a scroll of the same picture, or an edit of the same view that
    /// differs in at most half of it. `carry` is [`carried`]'s, over this
    /// render's plan.
    pub(super) fn start(
        &self,
        cache: &RenderCache,
        session: &Arc<GpuSession>,
        asked: Rect,
        req: &RenderRequest,
        carry: impl FnMut(usize, usize, Rect) -> Rect,
    ) -> Option<Start> {
        let last = self.held(cache)?;
        let (Slot::Device(held) | Slot::Both(_, held), Verdict::Passed, said) =
            cache.get(&last.output)?
        else {
            return None;
        };
        if !Arc::ptr_eq(&held.buffer.session, session) {
            return None;
        }
        let made = if last.of == self.of {
            Made::Beside(beside(held.shape.rect, asked)?)
        } else {
            if held.shape.rect != asked {
                return None;
            }
            let rect = self.differs(&last, req, carry)?.intersect(asked);
            if rect.pixels() * 2 > asked.pixels() {
                return None;
            }
            Made::But(part_or_pixel(rect, asked))
        };
        Some(Start {
            held,
            output: last.output,
            said,
            made,
        })
    }

    /// This view in place of the last, whose picture is let go where it is
    /// another view of the same one.
    pub(super) fn leave(self: Arc<Self>, cache: &RenderCache) {
        if let Some(last) = self.held(cache)
            && last.of == self.of
            && last.output != self.output
        {
            cache.remove(&last.output);
        }
        let bytes = size_of::<View>() + self.last.as_ref().map_or(0, |l| l.side.bytes());
        cache.put_state(self.at, self, bytes);
    }
}

impl Run<'_> {
    /// Each of `parts` of the targets' one picture rendered as a region of its
    /// own, left on the device; an empty one is passed over.
    pub(super) fn strips(
        &mut self,
        targets: &[At],
        kept: &[bool],
        parts: &[Rect],
    ) -> Result<Vec<(Resident, ParityClass)>, PixlError> {
        // The instances are built: a strip takes them as they are, and the
        // plan of what was asked stays for the next render's.
        self.before = None;
        let shape = self.shape.clone();
        let was = std::mem::replace(&mut self.viewing, Viewing::Strip);
        let strips = parts
            .iter()
            .filter(|s| !s.is_empty())
            .map(|&strip| {
                let made = self.render_done(targets, Some(strip), kept)?.pop();
                match made.map(|d: Done| (d.slot, d.said.parity)) {
                    Some((Slot::Device(r) | Slot::Both(_, r), parity)) if r.shape.rect == strip => {
                        Ok((r, parity))
                    }
                    _ => Err(PixlError::invariant("moved", "a strip was not made")),
                }
            })
            .collect::<Result<Vec<(Resident, ParityClass)>, PixlError>>();
        self.viewing = was;
        self.shape = shape;
        self.region = self.req.roi.map(|_| RegionReport {
            inexact: Vec::new(),
        });
        strips
    }

    /// Node `uid`'s picture on `asked` from `start`: each part rendered as a
    /// region of its own, then all put together. The report has the node once,
    /// saying what was made.
    pub(super) fn moved(
        &mut self,
        targets: &[At],
        kept: &[bool],
        ((uid, at), kind): (At, &'static str),
        (asked, cache): (Rect, &RenderCache),
        start: Start,
    ) -> Result<(Slot, Said), PixlError> {
        let started = Instant::now();
        let Start {
            held,
            output,
            said,
            made,
        } = start;
        let parts: &[Rect] = match &made {
            Made::Beside(shown) => shown,
            Made::But(rect) => std::slice::from_ref(rect),
        };
        let mark = self.reports.len();
        let strips = self.strips(targets, kept, parts)?;
        let (strips, parities): (Vec<Resident>, Vec<ParityClass>) = strips.into_iter().unzip();
        let parity = parities.into_iter().fold(said.parity, ParityClass::max);
        // An edit takes the last view's buffer where the host has let it go: an
        // undo is then one more edit. A scroll cannot, and `View::leave` drops
        // what it started from.
        if matches!(made, Made::But(_)) {
            cache.remove(&output);
        }
        let session = held.buffer.session.clone();
        let picture = moved(&session, held, &strips, asked)?;
        let line = match made {
            // Full-width strips are rows, those beside what is held columns.
            Made::Beside(shown) => {
                let rows = shown[0].height + shown[1].height;
                let columns = shown[2].width + shown[3].width;
                match (rows, columns) {
                    (rows, 0) => format!("moved: {rows} rows made"),
                    (0, columns) => format!("moved: {columns} columns made"),
                    (rows, columns) => format!("moved: {rows} rows and {columns} columns made"),
                }
            }
            Made::But(r) => format!(
                "the last view but for {}x{} at {},{}",
                r.width, r.height, r.x, r.y
            ),
        };
        let strips_said = self.reports.split_off(mark);
        self.reports.extend(
            strips_said
                .into_iter()
                .filter(|r| (r.uid, r.at) != (uid, at)),
        );
        self.reports.push(NodeReport {
            uid,
            kind,
            at,
            micros: started.elapsed().as_micros() as u64,
            rect: Some(asked),
            cache_hit: false,
            exact: true,
            detail: Some(line.clone()),
            device: NodeDevice::Gpu,
            parity,
        });
        let said = Said {
            detail: Some(Cow::Owned(line)),
            parity,
        };
        Ok((Slot::Device(picture), said))
    }
}
