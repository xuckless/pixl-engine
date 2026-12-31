//! DNG: PIXL's own reader and writer (Pass 6b), written from Adobe's
//! Digital Negative specification 1.7.1.0 (September 2023).
//!
//! - [`container`]: the TIFF structure, walked in place.
//! - [`lens`]: OpcodeList3 as a `LensCorrection` (Pass 61), pure and
//!   advisory.
//! - [`ljpeg`]: lossless JPEG (T.81 process 14), both ways.
//! - [`opcode`]: the opcode lists, read, and OpcodeList1 and 2 run on the
//!   mosaic (Pass 60).
//! - [`read`]: the raw image as a [`crate::raw::sensor::Sensor`], its
//!   previews, EXIF and what `probe` reports.
//! - [`write`]: `Encode::Dng` from any RAW PIXL reads, and
//!   `Encode::LinearDng`, a rendered frame as LinearRaw.

pub(crate) mod container;
pub(crate) mod lens;
pub(crate) mod ljpeg;
pub(crate) mod opcode;
pub(crate) mod read;
pub(crate) mod write;
