//! A scroll: a picture left on the device starts from the last view of it. What
//! both views show is copied there, and only the strips the new one shows beside
//! it are rendered, which the region contract makes the same bits as the whole.

use std::borrow::Cow;
use std::sync::Arc;
use std::time::Instant;

use super::{At, Run};
use crate::error::PixlError;
use crate::gpu::GpuSession;
use crate::gpu::exec::{Resident, Slot, moved};
use crate::gpu::spec::ParityClass;
use crate::graph::cache::{Said, Verdict};
use crate::graph::render::{NodeDevice, NodeReport, RegionReport};
use crate::graph::{NodeKey, Rect, RenderCache};

/// The one view a cache holds of a node's picture: under `at`, that the
/// picture `of` (its still key: everything but rectangles) was last left under
/// `output`.
#[derive(Clone, Copy)]
pub(super) struct View {
    pub(super) at: NodeKey,
    pub(super) of: NodeKey,
    pub(super) output: NodeKey,
}

/// What a moved picture starts from.
pub(super) struct Start {
    held: Resident,
    said: Said,
    /// What the new view shows beside the held one: above, below, left and
    /// right of what both do, at most two of them not empty.
    shown: [Rect; 4],
}

impl View {
    fn held(&self, cache: &RenderCache) -> Option<Arc<View>> {
        cache.state(&self.at)?.downcast::<View>().ok()
    }

    /// The last view, where it is of this picture, lies on `session`, covers at
    /// least half of `asked` and leaves at most two strips of it to draw.
    pub(super) fn start(
        &self,
        cache: &RenderCache,
        session: &Arc<GpuSession>,
        asked: Rect,
    ) -> Option<Start> {
        let last = self.held(cache).filter(|v| v.of == self.of)?;
        let (Slot::Device(held) | Slot::Both(_, held), Verdict::Passed, said) =
            cache.get(&last.output)?
        else {
            return None;
        };
        let both = held.shape.rect.intersect(asked);
        if !Arc::ptr_eq(&held.buffer.session, session)
            || both.is_empty()
            || both.pixels() * 2 < asked.pixels()
        {
            return None;
        }
        let shown = [
            Rect::span(asked.x, asked.y, asked.right(), both.y),
            Rect::span(asked.x, both.bottom(), asked.right(), asked.bottom()),
            Rect::span(asked.x, both.y, both.x, both.bottom()),
            Rect::span(both.right(), both.y, asked.right(), both.bottom()),
        ];
        (shown.iter().filter(|s| !s.is_empty()).count() <= 2).then_some(Start { held, said, shown })
    }

    /// This view in place of the last, whose picture is let go where it is
    /// another view of the same one.
    pub(super) fn leave(self, cache: &RenderCache) {
        if let Some(last) = self.held(cache)
            && last.of == self.of
            && last.output != self.output
        {
            cache.remove(&last.output);
        }
        cache.put_state(self.at, Arc::new(self), size_of::<View>());
    }
}

impl Run<'_> {
    /// Node `uid`'s picture on `asked` from `start`: each strip rendered as a
    /// region of its own, then all put together. The report has the node once,
    /// saying what was made.
    pub(super) fn moved(
        &mut self,
        targets: &[At],
        kept: &[bool],
        ((uid, at), kind): (At, &'static str),
        asked: Rect,
        start: Start,
    ) -> Result<(Slot, Said), PixlError> {
        let started = Instant::now();
        let Start { held, said, shown } = start;
        // The instances are built: a strip takes them as they are, and the
        // plan of what was asked stays for the next render's.
        self.before = None;
        let shape = self.shape.clone();
        let mark = self.reports.len();
        self.moving = true;
        let strips = shown
            .iter()
            .filter(|s| !s.is_empty())
            .map(|&strip| {
                let made = self.render_done(targets, Some(strip), kept)?.pop();
                match made.map(|d| (d.slot, d.said.parity)) {
                    Some((Slot::Device(r) | Slot::Both(_, r), parity)) if r.shape.rect == strip => {
                        Ok((r, parity))
                    }
                    _ => Err(PixlError::invariant("moved", "a strip was not made")),
                }
            })
            .collect::<Result<Vec<(Resident, ParityClass)>, PixlError>>();
        self.moving = false;
        let (strips, parities): (Vec<Resident>, Vec<ParityClass>) = strips?.into_iter().unzip();
        self.shape = shape;
        self.region = self.req.roi.map(|_| RegionReport {
            inexact: Vec::new(),
        });
        let parity = parities.into_iter().fold(said.parity, ParityClass::max);
        let picture = moved(&held.buffer.session, &held, &strips, asked)?;
        // Full-width strips are rows, those beside what is held columns.
        let rows = shown[0].height + shown[1].height;
        let columns = shown[2].width + shown[3].width;
        let line = match (rows, columns) {
            (rows, 0) => format!("moved: {rows} rows made"),
            (0, columns) => format!("moved: {columns} columns made"),
            (rows, columns) => format!("moved: {rows} rows and {columns} columns made"),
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
