//! The multi-still nodes: pictures of one scene taken together. Inputs are
//! the graph's images (linear PixlRGB `f32`, colour 1 or 3 channels, alpha
//! beside); the old `multi` module decoded 8/16-bit rasters itself, and these
//! take what the graph already decoded and tagged. Each node reads its inputs
//! whole (`Reach::Whole`) and cuts the answer to the region asked, so a
//! region render equals the full render cut.

pub mod align_translation;
pub mod focus_stack;
pub mod frame_use;
pub mod merge_hdr;

use crate::color::pixlrgb;
use crate::error::PixlError;
use crate::graph::{ImageValue, Rect};
use crate::par;

/// An image's luma plane: PixlRGB weights for colour, the sample for grey.
/// Alpha plays no part.
pub(crate) fn luma_of(
    img: &ImageValue,
    threads: &crate::par::Threads,
) -> Result<Vec<f32>, PixlError> {
    let rgb = img.rgb.cpu()?;
    let w = pixlrgb::luma();
    let colour = img.channels == 3;
    let mut out = vec![0f32; img.rect.pixels()];
    par::for_each_run_min(
        &mut out,
        1,
        par::MIN_UNITS_PER_RUN,
        threads,
        |first, run| {
            for (i, v) in run.iter_mut().enumerate() {
                let k = first + i;
                *v = if colour {
                    w[0] * rgb[k * 3] + w[1] * rgb[k * 3 + 1] + w[2] * rgb[k * 3 + 2]
                } else {
                    rgb[k]
                };
            }
        },
    );
    Ok(out)
}

/// Refuse a frame list whose pictures are not all `rect`, naming `field`.
pub(crate) fn same_rect(
    images: &[&std::sync::Arc<ImageValue>],
    rect: Rect,
    field: &str,
) -> Result<(), PixlError> {
    match images.iter().position(|i| i.rect != rect) {
        Some(k) => Err(PixlError::invalid(
            field,
            format!(
                "frame {k} covers {:?} and frame 0 covers {rect:?} — every frame must be one geometry; crop or resample them to frame 0's",
                images[k].rect
            ),
        )),
        None => Ok(()),
    }
}
