//! A caller's font file, parsed once for refusal and kept as bytes.

use super::web_font::{self, FontFormat};
use crate::error::PixlError;

/// One variation axis of a variable font.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FontAxis {
    /// The axis's four-byte OpenType tag, e.g. `wght`.
    pub tag: [u8; 4],
    /// The least value, in the axis's own units.
    pub min: f32,
    /// The value when none is set, in the axis's own units.
    pub default: f32,
    /// The greatest value, in the axis's own units.
    pub max: f32,
}

/// A font's bytes and the face inside them (TrueType or OpenType/CFF,
/// unpacked when the file was WOFF; a collection's face by `index`). Built by the caller
/// with [`FontData::parse`] and handed to the render in
/// `Resources::fonts`; the engine never discovers a font.
#[derive(Debug, Clone, PartialEq)]
pub struct FontData {
    pub(crate) bytes: Vec<u8>,
    pub(crate) index: u32,
    units_per_em: u16,
    axes: Vec<FontAxis>,
}

impl FontData {
    /// Parse `bytes`, a file of `format`, as the font at `index` (0 for a
    /// single font). Refused by `format` when the bytes are not that format
    /// or unpack to more than its `max_bytes`, by `bytes` when it is not a
    /// font ttf-parser reads or has a glyph that asks for more work than one
    /// glyph may (composite, subroutine or paint fan-out, or a loop), by
    /// `index` when the collection has no such face.
    pub fn parse(bytes: Vec<u8>, format: FontFormat, index: u32) -> Result<FontData, PixlError> {
        use rustybuzz::ttf_parser::FaceParsingError as E;
        let one_face = |index: u32| match index {
            0 => Ok(()),
            _ => Err(PixlError::invalid(
                "index",
                format!("the file has no face {index}"),
            )),
        };
        // A web font unpacks to the one face asked for.
        let (bytes, index) = match format {
            FontFormat::OpenType => match bytes.first_chunk::<4>() {
                Some(b"wOFF" | b"wOF2") => {
                    return Err(PixlError::invalid(
                        "format",
                        "the bytes are a web font, not OpenType — state Woff or Woff2",
                    ));
                }
                _ => (bytes, index),
            },
            FontFormat::Woff { max_bytes } => {
                one_face(index)?;
                (web_font::woff(&bytes, max_bytes)?, 0)
            }
            FontFormat::Woff2 { max_bytes } => (web_font::woff2(&bytes, index, max_bytes)?, 0),
        };
        let (units_per_em, axes) = {
            let face = rustybuzz::ttf_parser::Face::parse(&bytes, index).map_err(|e| match e {
                E::FaceIndexOutOfBounds => {
                    PixlError::invalid("index", format!("the file has no face {index}"))
                }
                other => PixlError::invalid("bytes", format!("not a readable font: {other}")),
            })?;
            let axes = face
                .variation_axes()
                .into_iter()
                .map(|a| FontAxis {
                    tag: a.tag.to_bytes(),
                    min: a.min_value,
                    default: a.def_value,
                    max: a.max_value,
                })
                .collect();
            super::budget::face(&face)?;
            (face.units_per_em(), axes)
        };
        Ok(FontData {
            bytes,
            index,
            units_per_em,
            axes,
        })
    }

    /// Font design units per em.
    pub fn units_per_em(&self) -> u16 {
        self.units_per_em
    }

    /// The variation axes (empty for a static font).
    pub fn axes(&self) -> &[FontAxis] {
        &self.axes
    }

    /// The face, for outlines and metrics.
    pub(crate) fn face(&self) -> Result<rustybuzz::ttf_parser::Face<'_>, PixlError> {
        rustybuzz::ttf_parser::Face::parse(&self.bytes, self.index).map_err(|e| {
            PixlError::invariant("fonts", format!("a parsed font stopped parsing: {e}"))
        })
    }

    /// The shaping face with `variations` set.
    pub(crate) fn shaper(
        &self,
        variations: &[([u8; 4], f32)],
    ) -> Result<rustybuzz::Face<'_>, PixlError> {
        let mut face = rustybuzz::Face::from_slice(&self.bytes, self.index)
            .ok_or_else(|| PixlError::invariant("fonts", "a parsed font stopped parsing"))?;
        let rows: Vec<rustybuzz::Variation> = variations
            .iter()
            .map(|(t, v)| rustybuzz::Variation {
                tag: rustybuzz::ttf_parser::Tag::from_bytes(t),
                value: *v,
            })
            .collect();
        face.set_variations(&rows);
        Ok(face)
    }
}

/// `face` with `variations` set (an axis the font lacks is skipped by the
/// caller beforehand).
pub(crate) fn set_variations(
    face: &mut rustybuzz::ttf_parser::Face<'_>,
    variations: &[([u8; 4], f32)],
) {
    for (t, v) in variations {
        let _ = face.set_variation(rustybuzz::ttf_parser::Tag::from_bytes(t), *v);
    }
}
