//! Text as nodes: `TextShape` (spans to glyphs), `TextLayout` (glyphs to
//! positions), `TextMetrics` (what the layout says of itself) and
//! `GlyphOutlines` (placed glyphs to Bézier geometry). Fill or stroke the
//! geometry with `VectorFill` / `VectorStroke`. The pure maths is
//! `crate::text`; what is and is not supported is `docs/engine/text.md`.

pub mod glyph_colour_layers;
pub mod glyph_outlines;
pub mod glyph_run;
pub mod text_layout;
pub mod text_metrics;
pub mod text_shape;
