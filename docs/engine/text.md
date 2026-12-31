# Text (`src/text/`, `src/graph/nodes/text/`, S8)

Text is real fonts, shaping, OpenType and layout, as graph nodes over a pure
module. **The font bytes are the caller's**: `Resources::fonts` maps a key to
an `Arc<FontData>` (`FontData::parse(bytes, format, face_index)` refuses bytes
that are not the stated format by `format`, a font ttf-parser cannot read by
`bytes`, a missing collection face by `index`). The
engine discovers no system font and picks no fallback: a span states its font
key and an ordered `fallback_fonts`; a character no stated font covers is
refused naming the character and the field (`spans[i].fallback_fonts`), never
drawn as a box.

## Dependencies

`rustybuzz` 0.20 (shaping, a HarfBuzz port, MIT; re-exports `ttf-parser`
0.25, MIT/Apache-2.0, which reads the outlines and applies variations),
`unicode-bidi` (UAX #9, MIT/Apache-2.0), `unicode-linebreak` (UAX #14,
Apache-2.0) and `brotli-decompressor` (WOFF 2.0, BSD-3-Clause or MIT). All pure Rust, all inside `deny.toml`'s allow-list. They are
**non-optional** (small, no C, and `crate::text` is plain maths with no graph
types); the nodes live with the rest of the graph. `unicode-segmentation` is not used: clusters come from the
shaper.

## Web fonts

The caller states the file's `FontFormat`: `OpenType`, `Woff { max_bytes }` or
`Woff2 { max_bytes }`. A web font handed in as `OpenType`, or the reverse, is
refused by `format`; nothing is recognised by its bytes. `max_bytes` is the most
the font may unpack to: the sizes the file states are held to it before
anything is allocated, and the rebuilt tables as they grow (`format.max_bytes`).

`src/text/web_font.rs` is written from the two W3C Recommendations. It unpacks to
one plain font, the face asked for; a WOFF 2.0 collection's other faces are read
past. The transformed `glyf`, `loca` and `hmtx` tables are rebuilt. A file whose
stated length, tags, table sizes or transforms do not agree is refused by
`bytes`. The extended metadata and the private block are not read. Table
checksums are neither checked nor written: the font stays in memory.

Brotli is the `brotli-decompressor` crate, the decoder
alone. Its one call is in `woff2`:
`Decompressor::new(reader, buffer_size)`, read through `std::io::Read`.

## A font's own programs

`FontData::parse` counts, once, what every glyph would cost to draw: `glyf`
points through composite components, `CFF `/`CFF2` charstring tokens through
subroutine calls (and `seac`), COLR paint nodes and the outlines they fill. A
font with a glyph over 2^20 steps, or 2^28 steps in all, is refused by `bytes`
(`src/text/budget.rs`), as is one that cannot be counted: a composite or paint
graph that loops or nests past what ttf-parser follows, a `CFF2` call target or
`blend` count that is itself blended, a `seac` in a CID-keyed program or on a
name two of its first 4096 glyphs share, and FDSelect ranges or COLR base
glyphs out of rising order. ttf-parser bounds
only depth and cannot be stopped once started. A PDF's bare CFF program is held
to the same counts. One call's outlines hold at most 2^24 knots (`glyphs`), and
cancel is checked between glyphs.

## The pipeline

`TextShape → TextLayout → GlyphOutlines → VectorFill / VectorStroke`, with
`TextMetrics` reading the laid glyphs.

- **`TextShape`**: spans to `Value::Glyphs` (stage `Shaped`: glyph ids,
  advances, offsets, clusters as byte ranges of the text, bidi levels, the
  font key / size / variation coordinates / vertical metrics per style).
  Bidi (UAX #9) runs over the spans' concatenated text with the stated
  `direction`: `LeftToRight` and `RightToLeft` are the paragraph's base
  direction (embedded runs still reorder), `FromText` takes it from each
  paragraph's first strong character (a stated mode of the algorithm),
  `TopToBottom { form, combine }` is vertical: `Upright` stands every character
  upright in the text's order, `Mixed` follows UAX #50 (Han, kana, Hangul,
  symbols upright; Latin, digits and Arabic turned a quarter clockwise in runs,
  shaped along the line and reordered by the bidi algorithm under a
  left-to-right base; brackets stay upright and take the font's `vert` forms), and `combine`
  (`None`, `Digits { at_most }`, `DigitsAndLetters { at_most }`, 2 to 4) sets a
  short run level in one em of the column, centred, and smaller where it is
  wider than the em (tate-chu-yoko). Runs break by span, font choice
  (per character: the span's font if it covers, else the previous
  character's font, else the first covering fallback) and bidi level, and are
  shaped separately: **kerning and ligatures do not cross a span boundary**.
  Format characters (ZWJ, bidi marks, variation selectors) need no glyph;
  line-break characters (`\n`, `\r`, VT, FF, NEL, LS, PS) take no glyph, layout
  reads the break from the text. Features are `(tag, value)` rows, variation
  axes `(tag, value)` rows (the primary font must have the axis and the value
  must lie in its range; a fallback applies the rows whose axis it has),
  `language` (BCP 47 or `Unspecified`) and `script` (ISO 15924 or `FromText`)
  go to the shaper. A tab needs no glyph in any font: it is shaped as a space
  and drawn as nothing, its room being layout's. `letter_spacing` is added after every cluster, `word_spacing`
  after spaces; letter spacing disconnects Arabic-like joins, so leave it 0.
- **`TextLayout`**: line breaks by UAX #14 (greedy; a word wider than the
  line stays whole and overflows; never inside a cluster), reordering by UAX #9 L2 with L1 for
  trailing spaces (hung, not counted in alignment; interior L1 is not
  applied), alignment `Start | Centre | End | Justify { last_line, gaps }` (`Start` and
  `End` are the paragraph's own edges, on a path too; justification widens the gaps
  `gaps` names equally: `Spaces`, or `SpacesAndCjk`, which adds those between
  two characters when either is Han, kana, bopomofo or their punctuation; a
  line with no such gap stays as set), `block_align` (`Start | Centre | End`:
  where the lines stand in a box bounded that way, its height or for vertical
  text its width; lines that overflow stay at the start), line height `FromFontMetrics | Multiple |
  Pixels` (half-leading above and below), `paragraph_spacing`,
  `first_line_indent`, `tabs` (stops, then every `interval`) and `overflow`
  (`Refuse` errors naming the text, `Clip` drops it, `Report` lays it out past
  the frame and lists it). Frames: `Point` (no wrapping), `Box`, `Chain`
  (threaded boxes; a line that does not fit a box is re-broken in the next),
  and `Path` along the `path` Geometry input (one line; each glyph centred by
  its advance on the arc and turned by the tangent; glyphs beyond the ends
  are overflow, extrapolated along the end tangents under `Report`; subpaths
  are joined by straight segments, closed ones refused).
- **Hyphenation**: a soft hyphen (U+00AD) is a break. A line broken at one
  ends with the font's hyphen (U+2010, else U+002D; refused by `glyphs` when it
  has neither), and one with no room for it is not broken there. Its glyph is
  added past the shaped ones and stands for the soft hyphen's bytes.
  A word is letters with their combining marks and ZWJ/ZWNJ (Indic patterns
  hold viramas); joiners do not count towards `before`/`after`.
  `Hyphenator::parse(patterns, exceptions)` reads TeX's pattern files (the
  caller's: they are data with their own licences, and which language a text is
  in is the caller's to say) and `hyphenate(text, before, after)` puts the soft
  hyphens in before shaping. A ligature the font makes across one is not split.
- **`TextMetrics`**: a `Measurement` holding `TextMetricsReport` (every line's
  text bytes, bounds, baseline, ascent, descent, visible width, direction;
  overflowed byte ranges; the union of bounds). Auto-layout reads this
  instead of an advance per character.
- **`GlyphOutlines`**: the font's contours as cubic knots (quadratics raised),
  variations applied, rotated and placed, glyph by glyph in placed order, one
  `Geometry`, non-zero rule. `TextAnimator` reads the same glyphs (its
  `glyphs` port) for per-glyph groups and anchors.

Sizes, spacings, axes, features' values and frame numbers are plain payload
numbers, so they animate through `Node.curves` (`/spans/0/size_px`,
`/spans/0/variations/0/value`, `/frame/Box/width`).

## Supported and not

Supported to the extent rustybuzz shapes: Latin with kerning and ligatures,
OpenType features, variable fonts, Arabic and Hebrew shaping with bidi
reordering, Indic and Southeast Asian syllables (rustybuzz's shapers), CJK,
mixed fonts by fallback, vertical text in a `TopToBottom` run (vertical
advances and origins from the font, glyphs upright, columns stacked right to
left in a `Point` or a `Box` frame: a point's origin is the top-right, a
box's `width` bounds the columns and its `height` must be `Fixed`).

Colour glyphs go through `GlyphColourLayers` (`palette` index stated,
`foreground` for the 0xFFFF entry, `resampler` for pictures); `GlyphOutlines`
still refuses one by `glyphs`, pointing there. In order of preference:

- **COLR v0 and v1**: fills, clips, clip boxes, transforms, the three
  gradients with their extends, and all 28 composite modes. Layers meet in
  linear light, as everywhere in the engine; a gradient's ramp between two
  stops is sRGB's, premultiplied, in 16 straight pieces. Variable COLR reads
  the style's axis values.
- **SVG**: the document of the glyph (gzipped or not) is wrapped so that only
  `glyph<id>` is drawn, read by the SVG importer and rendered at the size it is
  shown at, then moved into place. `currentColor` is `foreground` and
  `var(--colorN)` entry N of the stated CPAL palette, or its fallback in a font
  without one. Text in a glyph's document is left out: OpenType's SVG table does
  not allow it. Paint further than half an em outside the glyph's box is cut.
- **Bitmaps** (sbix, CBDT, EBDT): the strike nearest the size, resampled. PNG,
  32-bit BGRA, and grey or black strikes for a glyph with no outline. An
  embedded profile is not read: a strike is sRGB. JPEG and TIFF strikes are
  not read.

The device paints glyphs made only of fills; anything else is `None` with its
reason.

Not supported (stated, not guessed): vertical text on a path, font metrics varied by MVAR,
hanging punctuation, shaping across spans, interior bidi L1 resets, text selection and editing.
Per-glyph opacity is `TextAnimatorOpacity` (a coverage plane for a Composite `mask`), beside `TextAnimator`'s geometry.

A `ClipSource::Title` states `font: TextFont` (`Resource`) and lowers through
the text nodes. Layout's text hug reads `TextMetrics` bounds through
`GraphView::value`, not the 0.62 em guess.

## Lowering of a document `Text` layer

`DocumentLayerKind::Text` / `TextOnPath` lower to the nodes above with
`TextFont::Resource { key, fallback_fonts }` (the only font kind the graph
shapes; `Builtin` and `Caller` are refused by `kind.font`). The old fields
map: `text`, `size_px` into one span (direction `FromText`), `at` or `frames`
into a `Point` or a `Chain` (overflow `Clip`), the frames' alignment (all
frames must state the same) into `align`, lines `Multiple(1.25)`, tabs every
four ems, `colour` into a solid `VectorFill` (text is now filled, not stroked).
A `TextOnPath` layer is a `Path` frame, `Start`.
