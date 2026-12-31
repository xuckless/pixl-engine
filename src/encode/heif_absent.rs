//! The HEIF sink on iOS and iPadOS, where libheif is not linked: every call is
//! refused as `super::available` refuses it before a render starts.

pub use super::Params;
pub(crate) use super::TmapGainMap;
use crate::cancel::Cancel;
use crate::error::PixlError;
use crate::image::Image;
use crate::metadata::Meta;

pub fn encode(_: &Image, _: &Params, _: &Meta) -> Result<Vec<u8>, PixlError> {
    Err(super::no_avif())
}

pub(crate) fn encode_file(
    _: &Image,
    _: &Params,
    _: &Meta,
    _: Option<TmapGainMap<'_>>,
    _: Cancel<'_>,
) -> Result<Vec<u8>, PixlError> {
    Err(super::no_avif())
}
