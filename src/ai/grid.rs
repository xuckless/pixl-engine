//! Where a picture lands on a model's grid: the size a model is shown and
//! how the picture is placed on it. `segment` shows it a whole frame, the
//! inpainter a crop around a hole; both describe the grid the same way.

use super::segment::{GridRect, LetterboxAnchor, SegmentFit, SegmentSize};
use crate::error::PixlError;

/// Where a `fw × fh` picture lands on the grid: the grid's size, and the
/// content rectangle inside it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Geometry {
    pub gw: u32,
    pub gh: u32,
    pub content: GridRect,
}

/// The grid `size` describes for a `fw × fh` picture, and where `fit` puts
/// the picture on it.
pub(crate) fn geometry(size: SegmentSize, fit: SegmentFit, fw: u32, fh: u32) -> Geometry {
    let scaled = |s: f64| {
        (
            ((fw as f64 * s).round() as u32).max(1),
            ((fh as f64 * s).round() as u32).max(1),
        )
    };
    let (gw, gh, cw, ch) = match size {
        SegmentSize::Fixed { width, height } => match fit {
            SegmentFit::Stretch => (width, height, width, height),
            SegmentFit::Letterbox { .. } => {
                let s = (width as f64 / fw as f64).min(height as f64 / fh as f64);
                let (cw, ch) = scaled(s);
                (width, height, cw.min(width), ch.min(height))
            }
        },
        SegmentSize::LongestSide { longest, multiple } => {
            let (cw, ch) = scaled(longest as f64 / fw.max(fh) as f64);
            let (gw, gh) = (
                cw.div_ceil(multiple) * multiple,
                ch.div_ceil(multiple) * multiple,
            );
            match fit {
                SegmentFit::Stretch => (gw, gh, gw, gh),
                SegmentFit::Letterbox { .. } => (gw, gh, cw, ch),
            }
        }
    };
    let (x, y) = match fit {
        SegmentFit::Letterbox {
            anchor: LetterboxAnchor::Centre,
            ..
        } => ((gw - cw) / 2, (gh - ch) / 2),
        _ => (0, 0),
    };
    Geometry {
        gw,
        gh,
        content: GridRect {
            x,
            y,
            width: cw,
            height: ch,
        },
    }
}

/// A grid's numbers, refused under `field.size…` / `field.fit…`.
pub(crate) fn validate(size: SegmentSize, fit: SegmentFit, field: &str) -> Result<(), PixlError> {
    match size {
        SegmentSize::Fixed { width, height } => {
            if !(8..=8192).contains(&width) || !(8..=8192).contains(&height) {
                return Err(PixlError::invalid(
                    &format!("{field}.size.width"),
                    format!("each side must be 8–8192, got {width}×{height}"),
                ));
            }
        }
        SegmentSize::LongestSide { longest, multiple } => {
            if !(8..=8192).contains(&longest) {
                return Err(PixlError::invalid(
                    &format!("{field}.size.longest"),
                    format!("must be 8–8192, got {longest}"),
                ));
            }
            if multiple == 0 || multiple > longest {
                return Err(PixlError::invalid(
                    &format!("{field}.size.multiple"),
                    format!("must be 1–{longest}, got {multiple}"),
                ));
            }
        }
    }
    if let SegmentFit::Letterbox { fill, .. } = fit {
        for (c, v) in [("r", fill.r), ("g", fill.g), ("b", fill.b)] {
            if !v.is_finite() {
                return Err(PixlError::invalid(
                    &format!("{field}.fit.fill.{c}"),
                    format!("must be finite, got {v}"),
                ));
            }
        }
    }
    Ok(())
}
