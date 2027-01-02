//! Motion analysis and keying as nodes. **Inputs are linear PixlRGB** (the
//! kernels in `crate::keying`, `crate::tracking` and `crate::clipfx` were
//! written for "linear-ish" 0..=1 pictures; thresholds and tolerances here
//! are in PixlRGB units, 1.0 = SDR white). Nodes that look across frames ask
//! their input at a stated window of times (`Op::times`), oldest first, and
//! see exactly that window: a recursive follower starts at the window's first
//! frame, which the payload states. Every one asks its whole input, so a
//! region is the full render cut.

pub mod chroma_key;
pub mod corner_pin;
pub mod flow_frames;
pub mod keyer;
pub mod mask_stabilise;
pub mod mask_transport;
pub mod optical_flow;
pub mod planar_track;
pub mod stabilise;

use crate::error::PixlError;
use crate::graph::{ImageValue, Inputs, NodeKey, RenderCache, RenderSpan};
use crate::time::{Rational, Time, scaled};
use std::borrow::Cow;
use std::sync::Arc;

/// Which luma of a frame a block search matches: part of a kept search's key.
#[derive(Debug, Clone, Copy)]
pub(crate) enum Luma {
    /// The mean of the three channels (`clipfx::block_flow`).
    Mean,
    /// PixlRGB's luma (`multi::luma_of`), as the mask holds match.
    Weighted,
}

/// A node's block searches between frames of its window, each kept in the
/// caller's cache under the two frames' keys, the luma, size, block, radius
/// and the device that searched: a device's sums need not round as the CPU's,
/// so neither reads the other's.
pub(crate) struct Flows {
    luma: Luma,
    /// 0 the CPU, else the session's number.
    device: u64,
    size: [u32; 2],
    block: u32,
    search: i32,
    /// The searches the cache held, and those asked for.
    pub(crate) held: u32,
    pub(crate) of: u32,
}

impl Flows {
    /// `device`'s searches of `luma`, none asked for yet.
    pub(crate) fn new(luma: Luma, device: u64, size: [u32; 2], block: u32, search: i32) -> Flows {
        Flows {
            luma,
            device,
            size,
            block,
            search,
            held: 0,
            of: 0,
        }
    }

    /// Where the search from frame `a` to frame `b` is kept, both places among
    /// the port 0 inputs of `read`; none where `read` has no such frame.
    pub(crate) fn key(&self, read: &[(usize, NodeKey)], pair: [usize; 2]) -> Option<NodeKey> {
        let frame = |at: usize| read.iter().filter(|r| r.0 == 0).nth(at).map(|r| r.1);
        let [a, b] = pair.map(frame);
        let stated = [self.size[0], self.size[1], self.block, self.search as u32];
        let payload: Vec<u8> = stated.iter().flat_map(|v| v.to_le_bytes()).collect();
        let kind = match self.luma {
            Luma::Mean => "Flow.mean",
            Luma::Weighted => "Flow.weighted",
        };
        let (full, span) = (Rational::raw(1, 1), RenderSpan::Instant);
        let frames = [(0, a?), (0, b?)];
        Some(NodeKey::of(
            kind,
            &payload,
            &[],
            &frames,
            None,
            full,
            span,
            None,
            self.device,
            None,
        ))
    }

    /// The CPU's search for `pair`: the cache's, else what `find` makes, kept.
    pub(crate) fn between(
        &mut self,
        cache: Option<&RenderCache>,
        read: &[(usize, NodeKey)],
        pair: [usize; 2],
        find: impl FnOnce() -> Result<Vec<[i32; 2]>, PixlError>,
    ) -> Result<Arc<Vec<[i32; 2]>>, PixlError> {
        self.of += 1;
        let kept = cache.zip(self.key(read, pair));
        let held = kept.and_then(|(c, key)| c.state(&key)?.downcast::<Vec<[i32; 2]>>().ok());
        if let Some(flow) = held {
            self.held += 1;
            return Ok(flow);
        }
        let flow = Arc::new(find()?);
        if let Some((cache, key)) = kept {
            let bytes = std::mem::size_of_val(flow.as_slice());
            cache.put_state(key, flow.clone(), bytes);
        }
        Ok(flow)
    }

    /// The report's line, where the cache held a search.
    pub(crate) fn line(&self) -> Option<String> {
        (self.held > 0).then(|| format!("the cache kept {} of {} searches", self.held, self.of))
    }
}

/// The most frames a window may hold (over two minutes at 30 a second): every
/// one is planned, and its picture held, at once.
const MAX_WINDOW: u32 = 4096;
/// The largest block, and the farthest one is searched for, in pixels, as
/// `FlowFrames` bounds them: the search costs the square of its radius.
pub(crate) const MAX_BLOCK: u32 = 256;
pub(crate) const MAX_SEARCH: i32 = 256;

/// Refuse a window that holds no frame, or more than one may.
pub(crate) fn check_window(frames: u32) -> Result<(), PixlError> {
    if !(1..=MAX_WINDOW).contains(&frames) {
        return Err(PixlError::invalid(
            "frames",
            format!("must be 1..={MAX_WINDOW}, got {frames}"),
        ));
    }
    Ok(())
}

/// A pixel length at a proxy render's `scale`, to the whole pixel.
pub(crate) fn proxy_px(n: impl Into<f64>, scale: Rational) -> f64 {
    (n.into() * scale.to_f64()).round()
}

/// Points in canvas pixels at a proxy render's `scale`.
pub(crate) fn proxy_quad(q: [[f32; 2]; 4], scale: Rational) -> [[f32; 2]; 4] {
    q.map(|p| p.map(|v| (f64::from(v) * scale.to_f64()) as f32))
}

/// Refuse a search radius outside `0..=MAX_SEARCH`, by `field`.
pub(crate) fn check_search(field: &str, search: i32) -> Result<(), PixlError> {
    if !(0..=MAX_SEARCH).contains(&search) {
        return Err(PixlError::invalid(
            field,
            format!("must be 0..={MAX_SEARCH}, got {search}"),
        ));
    }
    Ok(())
}

/// `frames` times ending at `at`, `step` apart, oldest first.
pub(crate) fn window_times(at: Time, frames: u32, step: Time) -> Vec<Time> {
    (0..frames)
        .rev()
        .map(|k| {
            at - scaled(
                step,
                Rational {
                    num: i64::from(k),
                    den: 1,
                },
            )
        })
        .collect()
}

/// Refuse a block flow that cannot run; `block_field` is the payload's name
/// for the block's size.
pub(crate) fn check_flow(block_field: &str, block: u32, search: i32) -> Result<(), PixlError> {
    if !(1..=MAX_BLOCK).contains(&block) {
        return Err(PixlError::invalid(
            block_field,
            format!("must be 1..={MAX_BLOCK}, got {block}"),
        ));
    }
    check_search("search", search)
}

/// Every value on `port` that is an image.
pub(crate) fn images<'a>(inputs: &Inputs<'a>, port: usize) -> Vec<&'a Arc<ImageValue>> {
    inputs.images(port).collect()
}

/// An image's samples as three channels per pixel, borrowed where it has
/// them.
pub(crate) fn rgb3_of(img: &ImageValue) -> Result<Cow<'_, [f32]>, PixlError> {
    let rgb = img.rgb.cpu()?;
    Ok(if img.channels == 3 {
        Cow::Borrowed(rgb)
    } else {
        Cow::Owned(rgb.iter().flat_map(|g| [*g; 3]).collect())
    })
}

/// The window's pictures must share one size (the kernels index by it).
pub(crate) fn same_size<'a>(
    frames: &[&'a Arc<ImageValue>],
    field: &str,
) -> Result<&'a Arc<ImageValue>, PixlError> {
    let first = frames
        .first()
        .ok_or_else(|| PixlError::invalid(field, "no frames in the window"))?;
    if frames.iter().any(|f| f.rect != first.rect) {
        return Err(PixlError::invalid(
            field,
            "the window's frames differ in extent",
        ));
    }
    Ok(first)
}

#[cfg(test)]
mod tests {
    use super::optical_flow::{FlowComponent, OpticalFlow};
    use super::planar_track::PlanarTrack;
    use super::stabilise::Stabilise;
    use super::{MAX_BLOCK, MAX_SEARCH, check_flow};
    use crate::error::PixlError;
    use crate::graph::Op;
    use crate::time::Time;

    #[test]
    fn a_window_or_a_search_past_its_bound_is_refused_by_field() {
        let second = Time {
            ticks: 1,
            timescale: 1,
        };
        let track = PlanarTrack {
            frames: 2,
            step: second,
            initial: [[0.0; 2]; 4],
            search_radius: 4,
            template_inset: 0.0,
        };
        let flow = OpticalFlow {
            component: FlowComponent::X,
            block: 8,
            search: 4,
            step: second,
        };
        let steady = Stabilise {
            frames: 2,
            step: second,
            block: 8,
            search: 4,
            smoothing: 3,
        };
        let refused = [
            (
                PlanarTrack {
                    frames: u32::MAX,
                    ..track.clone()
                }
                .validate(),
                "frames",
            ),
            (
                PlanarTrack {
                    search_radius: i32::MAX,
                    ..track
                }
                .validate(),
                "search_radius",
            ),
            (
                OpticalFlow {
                    search: i32::MAX,
                    ..flow.clone()
                }
                .validate(),
                "search",
            ),
            (
                OpticalFlow {
                    block: u32::MAX,
                    ..flow
                }
                .validate(),
                "block",
            ),
            (
                Stabilise {
                    frames: 0,
                    ..steady
                }
                .validate(),
                "frames",
            ),
        ];
        for (got, want) in refused {
            assert!(
                matches!(&got, Err(PixlError::InvalidRequest { field, .. }) if field == want),
                "{want}: {got:?}"
            );
        }
    }

    #[test]
    fn a_block_flow_past_its_bounds_is_refused_by_field() {
        assert!(check_flow("flow_block", MAX_BLOCK, MAX_SEARCH).is_ok());
        for (block, search, want) in [
            (0, 4, "flow_block"),
            (u32::MAX, 4, "flow_block"),
            (1024, 2047, "flow_block"),
            (16, 257, "search"),
            (16, -1, "search"),
        ] {
            match check_flow("flow_block", block, search) {
                Err(PixlError::InvalidRequest { field, .. }) => assert_eq!(field, want),
                other => panic!("block {block}, search {search}: {other:?}"),
            }
        }
    }
}
