//! `jxl` of a build without the `jxl` feature: every call is refused.

pub(crate) use super::ExtraBox;
pub use super::Mode;
use super::no_encoder;
use crate::error::PixlError;
use crate::image::Image;
use crate::metadata::Meta;

pub fn encode_pixels(_: &Image, _: Mode, _: u8, _: u32, _: &Meta) -> Result<Vec<u8>, PixlError> {
    Err(no_encoder("jxl", "jxl"))
}

pub(crate) fn encode_with_boxes(
    _: &Image,
    _: Mode,
    _: u8,
    _: u32,
    _: &Meta,
    _: &[ExtraBox<'_>],
) -> Result<Vec<u8>, PixlError> {
    Err(no_encoder("jxl", "jxl"))
}

pub fn repack_jpeg(_: &[u8], _: u8, _: u32) -> Result<Vec<u8>, PixlError> {
    Err(no_encoder("jxl", "jxl"))
}
