//! `jxl` of a build without the `jxl` feature: every call is refused.

pub use super::Info;
use super::no_decoder;
pub(crate) use super::{Tile, TileSamples, jxl_info};
use crate::error::PixlError;
use crate::image::Image;
use crate::limits::Cap;

pub fn probe_jxl(_: &[u8]) -> Result<Info, PixlError> {
    Err(no_decoder("JPEG XL", "jxl"))
}

pub(crate) fn decode_jxl_capped(_: &[u8], _: usize, _: Cap<'_>) -> Result<Image, PixlError> {
    Err(no_decoder("JPEG XL", "jxl"))
}

pub(crate) fn decode_with_box(
    _: &[u8],
    _: usize,
    _: Cap<'_>,
) -> Result<(Image, Option<Vec<u8>>), PixlError> {
    Err(no_decoder("JPEG XL", "jxl"))
}

pub(crate) fn decode_tile(_: &[u8], _: usize) -> Result<Tile, PixlError> {
    Err(no_decoder("JPEG XL", "jxl"))
}

pub fn reconstruct_jpeg(_: &[u8]) -> Result<Vec<u8>, PixlError> {
    Err(no_decoder("JPEG XL", "jxl"))
}
