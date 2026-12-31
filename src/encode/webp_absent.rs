//! `webp` of a build without the `webp` feature: refused.

use super::no_encoder;
use crate::error::PixlError;
use crate::image::Image;
use crate::metadata::Meta;

pub fn encode(_: &Image, _: u8, _: bool, _: u8, _: &Meta) -> Result<Vec<u8>, PixlError> {
    Err(no_encoder("webp", "webp"))
}
