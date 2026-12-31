//! The print nodes: CMYK separations (`Value::Plates`), `PlateOverprint`,
//! `PlateTrap`, `PlateProof`, `EncodePlates` and a preflight. The caller's
//! CMYK ICC profile is a file in `Resources::files` (or on disk), named by a
//! [`FileSource`]; PIXL never invents one, and black generation is the
//! profile's business. The transform is perceptual with black-point
//! compensation, from the graph's linear PixlRGB (the old `print` module's
//! transform, from a decoded file's own profile). Spot colours are the
//! caller's: a coverage plane and a stated CMYK aim, no library behind them.
//! A picture with alpha is refused by `image` (compositing it over something
//! printable is the caller's decision, made with a `Composite` before it).

pub mod cmyk_separations;
pub mod encode_plates;
pub mod plate_overprint;
pub mod plate_proof;
pub mod plate_trap;
pub mod plates;
pub mod preflight;

use std::sync::Arc;

use crate::error::PixlError;
use crate::graph::{ImageValue, PlanCx};
use crate::print::{cmyk_profile, linear_to_inks};

use super::pipeline::FileSource;

/// The picture's inks, interleaved C, M, Y, K in `0..=1`, with the profile's
/// description. Refuses alpha by `image`.
pub(crate) fn separate(
    image: &Arc<ImageValue>,
    profile: &FileSource,
    cx: &PlanCx,
    threads: usize,
) -> Result<(Vec<f32>, String), PixlError> {
    if image.alpha.is_some() {
        return Err(PixlError::invalid(
            "image",
            "the picture has alpha — separations of transparent art need a compositing decision (over white? over the page?) that is the caller's to make: composite it first and wire the opaque picture",
        ));
    }
    let bytes = profile.bytes(cx.resources, "profile")?;
    let (cmyk, description) = cmyk_profile(&bytes)?;
    let inks = linear_to_inks(image.rgb.cpu()?, image.channels, &cmyk, threads)?;
    Ok((inks, description))
}
