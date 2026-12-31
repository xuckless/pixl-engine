//! `webp` of a build without the `webp` feature: every call is refused.

use super::no_decoder;
use crate::error::PixlError;
use crate::image::Image;
use crate::limits::Cap;
use crate::metadata::Meta;
use crate::source_info::WebpInfo;

pub(crate) fn decode_webp_capped(_: &[u8], _: Cap<'_>) -> Result<Image, PixlError> {
    Err(no_decoder("WebP", "webp"))
}

pub(crate) fn webp_info(_: &[u8]) -> Result<WebpInfo, PixlError> {
    Err(no_decoder("WebP", "webp"))
}

pub fn probe_webp(_: &[u8]) -> Result<(u32, u32, u8, Meta), PixlError> {
    Err(no_decoder("WebP", "webp"))
}
