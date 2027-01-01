//! Text: real fonts, shaping, OpenType, line breaking, bidirectional order,
//! layout and outlines. Pure maths with no graph types (the nodes in
//! `graph::nodes::text` call it); see `docs/engine/text.md` for what is and
//! is not supported.
//!
//! The pipeline is three data steps. [`shape::shape`] turns styled spans into
//! a [`GlyphsValue`] in `Stage::Shaped` (glyph ids, advances, offsets,
//! clusters, bidi levels; no positions). [`layout::lay_out_flow`] /
//! [`layout::lay_out_on_path`] position those glyphs and move the value to
//! `Stage::Laid`. [`outline::placed_paths`] turns placed glyphs into Bézier
//! contours, [`colour::placed_colour`] into the font's own colours. Font bytes are the caller's ([`FontData`]); the engine
//! discovers no fonts and picks no fallback.

pub(crate) mod budget;
pub mod colour;
pub mod font;
pub mod hyphenate;
pub mod layout;
pub mod outline;
pub mod shape;
pub mod web_font;

#[cfg(test)]
mod testfont;

use std::ops::Range;

use crate::error::PixlError;

pub use font::FontData;
pub use web_font::FontFormat;

/// What one run of glyphs was shaped with: the font (by the key the caller
/// stated), the size, the variation coordinates that font took, and its
/// vertical metrics scaled to `size_px`.
#[derive(Debug, Clone, PartialEq)]
pub struct GlyphStyle {
    /// The `Resources::fonts` key.
    pub font: String,
    /// Em size in pixels.
    pub size_px: f32,
    /// `(axis tag, value)` rows applied to the face (user-space values).
    pub variations: Vec<([u8; 4], f32)>,
    /// Pixels above the baseline (positive), from the font's hhea.
    pub ascent: f32,
    /// Pixels below the baseline (positive).
    pub descent: f32,
    /// Extra pixels between lines the font asks for (at least 0).
    pub line_gap: f32,
    /// What ends a line broken at a soft hyphen; `None` when the font has
    /// neither a hyphen nor a hyphen-minus.
    pub hyphen: Option<Hyphen>,
}

/// A font's hyphen (U+2010, else U+002D) at a size.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Hyphen {
    /// The hyphen's glyph index in the font.
    pub glyph_id: u16,
    /// Pixels.
    pub advance: f32,
}

/// How a glyph stands in its line.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlyphTurn {
    /// As the font draws it.
    Upright,
    /// Turned a quarter clockwise, as Latin runs down a vertical column.
    Sideways,
}

/// Which way the text runs: lines of glyphs left-right (`Horizontal`) or
/// columns top to bottom (`Vertical`, columns advancing right to left).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Flow {
    /// Lines run left to right, or right to left by level.
    Horizontal,
    /// Columns run top to bottom.
    Vertical,
}

/// A paragraph of the text (UAX #9's unit) and the direction it was
/// resolved to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Paragraph {
    /// Bytes of [`GlyphsValue::text`].
    pub text: Range<usize>,
    /// The paragraph's base direction is right to left.
    pub rtl: bool,
}

/// One shaped glyph, in logical (text) order.
#[derive(Debug, Clone, PartialEq)]
pub struct Glyph {
    /// The font's glyph index.
    pub glyph_id: u16,
    /// Index into [`GlyphsValue::styles`].
    pub style: usize,
    /// Pixels the pen moves along the flow after it (letter and word
    /// spacing included; a tab is resolved by layout).
    pub advance: f32,
    /// Pixels from the pen to the glyph's outline origin, `y` down.
    pub offset: [f32; 2],
    /// The bytes of [`GlyphsValue::text`] this glyph stands for (ligatures
    /// and clusters share a range).
    pub cluster: Range<usize>,
    /// UAX #9 embedding level (odd: right to left).
    pub level: u8,
    /// Upright or turned.
    pub orientation: GlyphTurn,
}

/// Where a [`GlyphsValue`] is in the pipeline; the data lives on the variant
/// that owns it.
#[derive(Debug, Clone, PartialEq)]
pub enum Stage {
    /// Shaped only: no position yet.
    Shaped,
    /// Positioned by `TextLayout`.
    Laid(layout::Laid),
}

/// What `Value::Glyphs` carries: positioned or unpositioned glyph runs with
/// their clusters back to the text.
#[derive(Debug, Clone, PartialEq)]
pub struct GlyphsValue {
    /// Every span's text concatenated; clusters are byte ranges into it.
    pub text: String,
    /// One entry a run's font, size and variations.
    pub styles: Vec<GlyphStyle>,
    /// Horizontal lines or vertical columns.
    pub flow: Flow,
    /// The paragraphs of `text`, in order.
    pub paragraphs: Vec<Paragraph>,
    /// Logical order. Control characters that break lines have no glyph.
    pub glyphs: Vec<Glyph>,
    /// Whether positions have been assigned.
    pub stage: Stage,
}

/// An OpenType tag (1 to 4 printable ASCII characters, padded with spaces)
/// from payload text; refused naming `field`.
pub fn tag(field: &str, s: &str) -> Result<[u8; 4], PixlError> {
    let ok = !s.is_empty() && s.len() <= 4 && s.bytes().all(|b| (0x20..=0x7e).contains(&b));
    if !ok {
        return Err(PixlError::invalid(
            field,
            format!("{s:?} is not an OpenType tag (1 to 4 printable ASCII characters)"),
        ));
    }
    let mut t = *b"    ";
    t[..s.len()].copy_from_slice(s.as_bytes());
    Ok(t)
}
