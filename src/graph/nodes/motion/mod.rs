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
use crate::graph::{ImageValue, Inputs};
use crate::time::{Rational, Time, scaled};
use std::sync::Arc;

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

/// An image's PixlRGB luma, one sample per pixel.
pub(crate) fn luma_of(img: &ImageValue) -> Result<Vec<f32>, PixlError> {
    let rgb = img.rgb.cpu()?;
    let w = crate::color::pixlrgb::luma();
    Ok(if img.channels == 1 {
        rgb.to_vec()
    } else {
        rgb.as_chunks::<3>()
            .0
            .iter()
            .map(|p| w[0] * p[0] + w[1] * p[1] + w[2] * p[2])
            .collect()
    })
}

/// An image's samples as three channels per pixel.
pub(crate) fn rgb3_of(img: &ImageValue) -> Result<Vec<f32>, PixlError> {
    let rgb = img.rgb.cpu()?;
    Ok(if img.channels == 3 {
        rgb.to_vec()
    } else {
        rgb.iter().flat_map(|g| [*g; 3]).collect()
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
