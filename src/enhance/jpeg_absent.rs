//! JPEG reconstruction in a build without the `jpeg` feature: refused.

use super::Reconstructed;
use crate::cancel::Cancel;
use crate::decode::no_decoder;
use crate::error::PixlError;
use crate::limits::Cap;
use crate::request::JpegReconstruct;

pub(crate) fn reconstruct(
    _: &[u8],
    _: &JpegReconstruct,
    _: &str,
    _: usize,
    _: Cancel,
    _: Cap<'_>,
) -> Result<Reconstructed, PixlError> {
    Err(no_decoder("JPEG", "jpeg"))
}
