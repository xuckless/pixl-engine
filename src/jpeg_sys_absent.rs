//! `jpeg_sys` of a build without the `jpeg` feature: every call is refused.

use crate::decode::jpeg::Header;
use crate::decode::no_decoder;
use crate::error::PixlError;
use crate::request::{DecodeReduce, Subsampling};

pub(crate) fn header(_: &[u8], _: &str) -> Result<Header, PixlError> {
    Err(no_decoder("JPEG", "jpeg"))
}

pub(crate) fn decompress(
    _: &[u8],
    _: u8,
    _: Option<DecodeReduce>,
    _: &str,
) -> Result<(u32, u32, Vec<u8>), PixlError> {
    Err(no_decoder("JPEG", "jpeg"))
}

pub(crate) fn compress(
    _: &[u8],
    _: (u32, u32, u8),
    _: u8,
    _: Subsampling,
    _: bool,
    _: &str,
) -> Result<Vec<u8>, PixlError> {
    Err(crate::encode::no_encoder("jpeg", "jpeg"))
}
