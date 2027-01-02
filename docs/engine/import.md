# Import: vector and layered files as graphs

Every importer returns a `Graph` (plus the pictures its `Still` nodes read, by
key) and a `skipped` / `notes` list. **Nothing is dropped silently and nothing
is guessed**: what an importer does not take is listed with its reason, and a
request it cannot honour is refused by the named field. Importers fetch
nothing (no external references) and take caller-stated tables for anything
that is a decision (fonts, CMYK profile, resampler).

| Importer | Source | Result | Code |
|---|---|---|---|
| `import_svg(request, namespace)` | SVG text | one `picture` output, `SvgImportReport` | `src/svg_import.rs` |
| `graph_from_pdf(request, namespace)` | PDF bytes | one graph per page, `PdfImportReport` | `src/pdf/`, `src/graph/lower/pdf/` |
| `graph_from_ai(request, namespace)` | Illustrator `.ai` (a PDF) | as PDF | same |
| `graph_from_eps(data, colour, limits, namespace)` | EPS preview only | `LayeredGraph` | `src/graph/lower/eps.rs` |
| `graph_from_psd` / `_gif` / `_tiff` | layered rasters | `LayeredGraph` | `src/graph/lower/layered_files.rs` |
| `graph_from_lottie(request, namespace)` | Lottie JSON | one `picture` output over time, `LottieImportReport` | `src/graph/lower/lottie.rs` |
| glTF | 3D scenes | see [scene.md](scene.md) | `src/graph/lower/gltf.rs` |

## Runs of paints

The SVG and PDF imports give three or more plain paints one after another as one
`Shapes` node ([graph.md](graph.md)) in place of a `PathLiteral`, a `VectorFill`
or `VectorStroke` and a `Composite` each (`src/graph/lower/runs.rs`). In a group,
a pattern cell or a soft mask's group the same is done inside it.

- **A plain paint:** a document path filled or stroked with a colour or a
  gradient a vector node holds, Normal, at any opacity. An SVG element's fill
  and stroke in one layer count, at opacity 1.
- **Ends a run:** a clip, mask or soft mask (on the paint, not only round it), a
  blend mode, an isolated group, a filter, a pattern, an image, text drawn from
  glyph runs, and an SVG gradient (a `RampFill` picture). An SVG fill and stroke
  in one layer below opacity 1 ends it too: they are composited together.
- **One or two** stay nodes of their own (`MIN_RUN`): few nodes, each path under
  its own id.
- **Where a path went:** the `Shapes` is named `first..last` by the names of the
  run's first and last `Composite`, and has the last one's id. `shapes[i]` is the
  i-th path in paint order; a fill followed by the stroke of the same path at the
  same opacity is one item. An element's id was never a node's name; `skipped`
  still names elements by it. The report's `line` counts paths and `Shapes`.
- **Pixels:** the same bits as the chain, but for an SVG element's fill and
  stroke that were one layer: laid one after the other, a sample may round
  differently.

## SVG

Nodes are built while the tree is walked. A leaf shape becomes `PathLiteral` +
`VectorFill` / `VectorStroke` -> `Composite` (through `layer_to_nodes`);
isolated groups (opacity < 1, a blend mode, a clip or a mask) are `Subgraph`s;
a pattern is a `Subgraph` cell repeated by `TileImage`; embedded PNGs
are `Still`/`RasterImage` -> `Place`; `<text>` is `TextShape` -> `TextLayout`
-> `GlyphOutlines` -> `VectorFill`.

| SVG | Taken | Listed in `skipped` |
|---|---|---|
| shapes, `path` (all commands, arcs to cubics), `fill-rule` | yes | `rx`/`ry` 0 is a line |
| transforms | the attribute, baked into points; stroke width by `sqrt(abs(det))`; values past the f32 range leave their element out | a shear on an image; a CSS `transform` |
| solid colours; gradients as `RampFill` | both units, `gradientTransform`, focal circle, stop alphas, hard stops, `spreadMethod`; colours mix on sRGB codes (each stretch as 16 linear pieces) | a focal circle not inside the outer one, which is moved in |
| `<pattern>` | any content, both units, `patternTransform`, `viewBox`, an `href` chain (32 links, as a gradient's) | a pattern on text, or one that draws itself |
| `clip-path`, `mask` | `<clipPath>` as silhouettes under `clip-rule`, `<mask>` by luminance on sRGB codes or by alpha, inside its box; both units; on the root too | basic shapes; the units of a `<text>`'s box |
| `<style>` | type, class, id and `*`, attributes, `:root`, `:empty`, `:not()`, the child and of-type classes, compounds, all four combinators; specificity, order, `!important` | states (`:hover`), pseudo-elements, escapes, at-rules |
| `<image>` PNG data URI | yes, `preserveAspectRatio` honoured | other media types, external references; a shear |
| `<use>`, `<symbol>`, a nested `<svg>` | with their viewports: size, `viewBox`, `preserveAspectRatio`, cut unless `overflow` is `visible` or `auto`; a symbol's `refX`/`refY` (numbers, percentages or `left`/`center`/`right`, `top`/`center`/`bottom` of its `viewBox`) stand where the viewport's top-left corner would | cycles; a `refX`/`refY` that is none of those |
| `<marker>` | `marker-start`, `-mid`, `-end` and `marker` on `path`, `line`, `polyline`, `polygon`: `refX`/`refY`, `markerWidth`/`Height`, `markerUnits`, `orient`, `viewBox`, `preserveAspectRatio`, `overflow`; directions by SVG 2 (bisector at a joint, a segment of no length heading as its neighbour, closed subpaths joined). The content's style comes from the `<marker>` alone | markers on other shapes; a value naming no `<marker>`; a marker that draws itself or has no size |
| `paint-order`, `vector-effect` | fill, stroke and markers in the order stated; `non-scaling-stroke` keeps the stroke's width and dashes in canvas pixels (and `markerUnits="strokeWidth"` follows) | other `vector-effect`s |
| `mix-blend-mode` | the separable names mapped (`multiply` to `exclusion`); any other mode refuses the import by `source.mix-blend-mode` | |
| `<text>`, `<tspan>` | `font-family`, `font-weight` and `font-style` through `SvgFonts`; `letter-spacing`, `word-spacing`; the baseline at `y`; `<textPath>` along a `<path>` from `startOffset`; gradients and patterns in user space. Characters keep document order; a `<tspan>` without `x`/`y` is a span of its block with its own font, size and spacing. White space collapses unless `xml:space="preserve"`. Outlines are moved by the transform and then filled on the canvas | a tspan's own paint, opacity or `text-anchor`; a paint measured by the text's box; a stroke; `text-decoration`; `dx`, `dy`, `rotate`, `textLength`, `x`/`y` past the first; `font-size` 0 |
| `filter` | `<filter>` and the CSS filter functions (below) | a filter under a rotation, shear or mirroring; see below |
| `foreignObject`, scripts | no: a `foreignObject` holds another language's document, which PIXL does not lay out | yes |

### Filters

Each `filter` item is one `SvgFilter` node ([graph.md](graph.md)) over what the
element draws, before its `clip-path`, `mask` and `opacity`. A filter that
cannot be taken whole is listed and the element drawn without it.

- **Primitives:** all of Filter Effects 1's: `feFlood`, `feOffset`, `feBlend`
  (the sixteen modes), `feComposite` (`arithmetic` too), `feMerge`,
  `feColorMatrix`, `feComponentTransfer`, `feGaussianBlur` (the exact Gaussian,
  3σ), `feDropShadow`, `feMorphology`, `feTile`, `feImage` of an embedded PNG,
  `feDisplacementMap`, `feConvolveMatrix`, `feTurbulence`,
  `feDiffuseLighting`, `feSpecularLighting`.
- **On the GPU:** a filter of `feFlood`, `feOffset`, `feGaussianBlur`,
  `feColorMatrix`, `feComponentTransfer`, `feBlend`, `feComposite`, `feMerge`
  and `feDropShadow` (and the CSS functions) has a GPU kernel; one with any
  other primitive is the CPU's ([graph.md](graph.md)).
- **Read:** `filterUnits`, `primitiveUnits`, the region and each primitive's
  subregion, `in`, `in2`, `result`, `href` chains, and
  `color-interpolation-filters` (`linearRGB` where unstated; sRGB primaries).
  `kernelUnitLength` unstated is one canvas pixel.
- **CSS functions:** `blur`, `brightness`, `contrast`, `drop-shadow`,
  `grayscale`, `hue-rotate`, `invert`, `opacity`, `saturate`, `sepia`, and
  `url()` among them, applied in order, on sRGB codes over the whole canvas.
- **Listed:** `BackgroundImage`, `BackgroundAlpha`, `FillPaint`,
  `StrokePaint`; `feImage` of an element or a file outside the document; a
  bounding box that is not known (a `<text>`); a filter on a `<tspan>`; values
  outside a node's bounds (64 steps, kernel order 32, 16 octaves, radius and σ
  1000 canvas pixels).
- **Stated limits:** the source is what the element draws on the canvas, and
  the region is cut to the canvas, so a blur or shadow of what lies outside it
  is not there. `baseFrequency` is cycles a user unit under either
  `primitiveUnits`.

`SvgImportRequest.fonts: SvgFonts { families: [SvgFontFamily { family, weights:
[from, to], weight_axis: Fixed | Variable, slant: Upright | Italic, font,
fallback_fonts }], unknown: Refuse | ListInSkipped }`: the first listed family
with a row of the text's weight and slant is used, and `Variable` sets the
font's `wght` axis to it. No nearest weight is chosen: a text with no row is
refused by `fonts.families` or listed, as `unknown` states. A viewBox or width and height is required.
Element count capped at 100 000, elements drawn (what `<use>`, patterns and
masks draw again counted again) at 1 000 000, style rules at 10 000, the elements their
combinators look at at 200 million; the canvas
and a pattern's cell are capped by `limits`. Refused by `source` as well:
`<use>`, patterns, clips and masks followed over 64 deep; isolated groups
(patterns, clipped viewports among them) over 32 deep; an `href` chain over 32
links; over 512 MiB copied out of the file into the graph (each redraw copies
its element's attributes, knots, stops and image again).

## Lottie (`src/graph/lower/lottie.rs`)

A layer's `ks` is one `Transform3` under its parent's. A shape's knots are the
animated leaves of a `PathLiteral`; `TrimPath`, `PathOutlineStroke` and
`PathGroup` take it to the canvas and `VectorFill` draws it, so nothing is
resampled at any scale. A picture or a precomposition goes through `Place`; a
late or stretched precomposition through `Retime`. A layer's opacity is a curve
that is 0 outside its own time. The report gives the frame rate and the first
and last moments.

A number animated by itself keeps its keys and easing. A leaf that depends on
several numbers or on a formula (a colour into linear light, an opacity held to
its range, a rectangle's corners, a curved motion path) has a key on every
frame: exact on frames, straight between them.

| Lottie | Taken | Listed in `skipped` |
|---|---|---|
| layers | shape, solid, null, precomposition (its time remap as `TimeRemap`), text, a picture (embedded PNG or JPEG, or the request's) | 3D, adjustment, audio; hidden ones |
| text | each document over its time: point and box text, line height, tracking, baseline shift, capitals, the six justifications, fill and stroke | animators, a path, small capitals |
| pose | anchor, position (split, curved), scale, rotation, skew, parents, opacity | |
| shapes | path, rectangle, ellipse, star; fill, stroke, dashes, gradients; groups; trim; repeater | roundness of a star, offset, pucker, twist, round corners, merges other than 1 |
| masks and mattes | add, subtract, intersect, inverted, opacity, expansion (`PathOffset`), feather (`PlaneBlur`, a quarter of it as sigma, at the layer's scale); alpha and luma mattes, inverted | other modes; a feather that differs across and down is their mean |
| other | the 16 blend modes | effects, layer styles, expressions |

A gradient is a `RampFill` under its shape's transform, with its opacity stops,
its movement and a radial one's highlight; a stretch between two stops is
sixteen straight pieces, because the file mixes on sRGB codes. A skew is a turn
and a scale between two more `Transform3`s. Copy `n` of a repeater is its
movement and turn taken `n` (and its offset) times and its scale to that power,
about the anchor. A rectangle, ellipse or star of direction 3 is wound the
other way. A scale that can reach 0 is held at 1e-6 (and, where it moves, keyed
on every frame), so a pop-in from nothing draws. A picture asset is decoded once
however many layers draw it. A line of text stands on its baseline; box text starts at the
box's top by whole lines, which other players may set a little differently.

The request gives what the file only names: `pictures: [LottiePicture { id,
source, format }]` by asset, and `fonts: LottieFonts { rows: [LottieFont {
name, font, fallback_fonts }], unknown: Refuse | ListInSkipped }` by the file's
font name. Caps: 100 000 layers and shape items drawn, 10 000 copies, 4 000 000
curve keys, constant numbers and path references, 64 groups and repeater copies
over one shape, 256 gradient stops, 20 000 vertices a path, 16 compositions
deep, 256 parents; the decoded pictures' pixels together count against
`limits.max_pixels`. Auto-orient is listed in `skipped`.

## PDF and Illustrator (`src/pdf/`, `src/graph/lower/pdf/`)

The reader is pure Rust and hand written (no dependency): objects, xref tables
and streams (hybrid, Prev chain), object streams, a rebuild-by-scan repair
(`repaired`), filters (Flate, LZW, ASCII85, ASCIIHex, RunLength, PNG/TIFF
predictors), image codecs written here from their standards (`ccitt.rs` T.4 and
T.6, `jbig2.rs` with `huffman.rs` T.88, `jpx.rs` T.800; DCT goes to the engine's decoder), Type 1
programs (`type1.rs`), functions of every type, the page tree with
inherited resources. **Hardening:** every offset, length and index is checked;
nesting depth 64; at most 4 M objects, 20 000 pages, 256 MiB decoded per
stream, reference chains 32, form depth 12, `q` depth 256, operand stack 4096;
image and canvas sizes are checked against `limits` before a buffer exists;
the cancel token is read every 64 operators. A page runs at most `max_paint_operations` form, soft mask and tile streams (and that many painting operators; a pattern counts once each time it is built), and a stream that runs itself is run once. A `/W` or `/W2` array of more than 2^20 widths, repeats included, makes its font unusable.

**Encrypted files** (`src/pdf/crypt.rs`, `cipher.rs`; ISO 32000-2 §7.6): the
standard security handler, revisions 2 to 6: RC4 with 40 to 128 bits, AES-128
and AES-256, strings and streams, `StmF`/`StrF`, `Identity` and a stream's own
`Crypt` filter, metadata left clear where `EncryptMetadata` is false. The
request's `password` is the user's or the owner's; an empty one is stated as
`""`. A missing or wrong one is refused by `password`, and so is one stated
for a file that is not encrypted. Revisions 2 to 4 read it in PDFDocEncoding;
5 and 6 take its UTF-8, the first 127 bytes, **without SASLprep**: a password
that SASLprep would change is stated already prepared. The report's
`encryption` gives the revision, which password opened the file and what `/P`
permits; PIXL enforces none of it. Not read: public-key and other handlers, and
embedded-file filters (`EFF`).

**Optional content** (`lower/pdf/layers.rs`, §8.11): the request's `layers` is
`FileDefault` (`/OCProperties /D`: `BaseState`, `ON`, `OFF`, `Intent`) or
`On(ids)`, the groups to draw, by object number; an id that is no group is
refused by `layers`. The report's `layers` lists each group's `id`, `name` and
whether it was on. Honoured: `BDC /OC` in any content stream and an XObject's
`/OC`; membership dictionaries with the four policies, and visibility
expressions (32 deep, 4096 terms). Where content is off nothing is painted, but
state, clips and the text pen go on. A group whose intent the configuration
does not name hides nothing. Usage application (`/AS`) is listed in `skipped`,
not applied; alternate configurations (`Configs`) are not read.

What the parsers bound (2026-12-29): an xref stream names no object past 4 M;
a repair reads each object no further than the next one found, in file order,
the later definition winning; object streams' offsets must increase; the
stream bytes searched and copied are at most four times the file and 16 MiB;
pages share the resources they inherit. A function is at most 4096 parts and
4 M numbers, is not made of itself, and a shading takes one function or one a
component. A predictor row, a JP2 palette's channels (64) and a CMap's ranges
(256 code lengths, 2^20 characters) are capped; a JBIG2 stream's bitmaps
(2^28 pixels, an empty one counting its rows), imported symbols (2^20 a
segment), kept symbols and patterns (2^22) and kept contexts are budgeted.

One graph per page (`PageSelection`); the canvas is the chosen box
(`PageBox`: media or crop) at `pixels_per_point`, `UserUnit` and `Rotate`
applied. The crop box is what it shares with the media box. `.ai` goes through the same reader; a file with no PDF stream (an old
PostScript `.ai`) is refused by `source`.

| PDF feature | Imported as | When not |
|---|---|---|
| paths, fill, stroke, even-odd, caps, joins, miter, dashes | `PathLiteral` -> `VectorFill`/`VectorStroke` -> `Composite`; under round or square caps each dash is a subpath of its own, a dash of no length 0.01 px long | dash lengths over 32 truncated; capped dashes of stroked text, or past 65536 dashes a stroke, are cut butt |
| clips (`W`, `W*`, form BBox, text render modes 4-7) | `VectorFill` -> `AlphaToPlane`, intersected by `PlaneCombine`, wired as the `Composite` mask | |
| DeviceGray, DeviceRGB, ICCBased, CalGray/CalRGB, Lab, Indexed | sRGB (grey on its curve) or the profile, to linear PixlRGB; Lab relative to its own white. An image's space is the file's, a DCT one's too; its JPEG profile is read only when the file states no space | an ICC profile that is not of its stated components |
| DeviceCMYK, Separation, DeviceN tints | through the caller's `cmyk: DeviceCmyk { Refuse, ListInSkipped, Profile(bytes) }` | per `cmyk` |
| shadings of every type (`sh`, PatternType 2) | an axial one, or a radial one from a point, that extends past both ends under an even transform: `VectorPaint::LinearGradient`/`RadialGradient`, 33 stops. Any other: a float picture of the canvas, each pixel computed at its centre (a patch as 16 × 16 quadrilaterals, a function of one input tabled at 4097 places) | a mesh of over 2^20 vertices |
| tiling patterns | the cell a `Subgraph`, repeated by `TileImage`; an uncoloured one in its ink. A pattern lies in the space of the stream that uses it | a cell that draws nothing |
| images: raw samples, DCT, JPEG 2000, fax, JBIG2, inline ones; `SMask`, stencil `Mask`, colour key, `ImageMask` | `Still` -> `Matrix4` -> `Place` (stencil: `LumaToPlane` -> `PaintFill`). A picture and its mask meet at the larger one's size | a mask's `/Matte` is undone in the image's own space, at a mask of the image's size; a colour key under an `/SMask` is ignored, as the standard says. JPEG 2000's high-throughput blocks (Part 15) |
| form XObjects | expanded in place; a Group that is isolated (`/I`), or met with alpha < 1, a blend or a soft mask is a `Subgraph` | cycles, depth over 12 |
| ExtGState: `LW LC LJ ML D Font CA ca BM SMask` | applied; `OP op OPM` as the request's `PdfOverprint` states: `Knockout` lists them, `Multiply` multiplies an object that names only some inks (Separation, DeviceN, DeviceCMYK under `OPM` 1) onto the page in linear light, so an ink both hold counts twice; a soft mask is its group's alpha (`AlphaToPlane`) or luminosity (`EncodedLumaToPlane`), intersected with the clip; its `/TR` as a `PlaneCurve` of 256 values | an unknown blend mode (Normal) |
| text: embedded TrueType, OpenType, CFF, Type 1 and Type 3, and the caller's `fonts` for those not embedded; simple fonts (every predefined encoding, `Differences`) and CID fonts under Identity-H, Identity-V, an embedded CMap or one of the caller's `cmaps` (vertical ones by `/W2` and `/DW2`) | `GlyphRun` -> `GlyphOutlines` -> `VectorFill`/`VectorStroke` at the file's own glyph positions (no shaping); a CFF or Type 1 program, and any font skewed or mirrored, as paths; a Type 3 glyph as its content | a font neither embedded nor stated; a CMap neither in the file nor in `cmaps` |
| annotations and form widgets, under `annotations: Draw` | the normal appearance (`/AP /N`, in the state `/AS` names) as a form, its `BBox` under `Matrix` laid on `Rect` (§12.5.5), over the page's content in `/Annots` order | hidden, no-view, invisible non-standard ones and ones with no appearance are listed; popups are closed, so nothing; `NoRotate` on a turned page is drawn turned. Under `Leave` a page with `/Annots` says so |
| form fields | not nodes: `PdfImportReport.fields`, by full name, with type and `/V` | XFA; a field of no known type; `/NeedAppearances` is noted, the stored appearances drawn |
| optional content, marked content | no | not read; a file with `/OCProperties` (every layer is drawn) says so |

### CMaps and fonts the file only names

The predefined CMaps of ISO 32000-2 table 116 other than `Identity-H/V` are
data PIXL does not hold: the caller gives their files in `cmaps`, by name, read
by the parser embedded ones use (`usecmap` looks there too, eight deep).

`fonts` maps a `/BaseFont` name, exactly, to a font file (`PdfFontFile`: bytes,
`format`, face `index`, `glyphs_by`). `PdfImportReport.fonts_asked` lists every
name asked for on the imported pages, stated or not.

- A simple font finds glyphs by its encoding; a non-symbolic one with no base
  encoding starts from StandardEncoding (§9.6.6.1), `Symbol` and
  `ZapfDingbats` excepted. The file's `/Widths` place the glyphs; with none (the
  standard 14), the supplied font's advances do.
- A composite font, `glyphs_by: Unicode`: each code's character, from
  `/ToUnicode` or from a `Uni*` CMap's own codes, is looked up in the font's
  `cmap`; a character it lacks is its `.notdef`, and a `/ToUnicode` entry of
  several characters is one. Widths stay the file's. No vertical glyph variants
  are substituted.
- `glyphs_by: Cid`: as for an embedded program. Right only for the font the
  file was made with or one of the same character collection.

Page output `image` = a `Crop` of the composited picture; pictures are in
`PdfImportReport.stills`, font programs in `fonts` (both go to
`Resources::stills` / `Resources::fonts`). The JPEGs a page or a form draws
are decoded side by side on the request's `threads` before they are drawn (two
or more of them; an inline image ends the look ahead).

## EPS

`graph_from_eps` never interprets PostScript. It reads the DOS EPS binary
header's TIFF preview (through the TIFF reader) or an `%%BeginPreview` bitmap,
and says in `notes` that the program was not drawn. A WMF-only preview, a
file with no preview, and a non-EPS file are refused by `data` with the
reason.

## PSD, GIF, TIFF

See [graph.md](graph.md#layered-files-lowerlayered_filesrs): PSD layers as
`Still` -> `Place` -> `Composite`, GIF frames under a `Sequence`, TIFF pages
as composites, adjustment layers as `Adjustment`; hidden layers, the
adjustments Adobe publishes no formula for and unsupported modes in `notes`.
What is held at once counts together against `limits.max_pixels`: a GIF's
frames; a PSD graph's layers, mask planes, canvas and profile copies (four
bytes a pixel); a TIFF's pages and their metadata.

### PSD in full

**Samples.** 8, 16 and 32-bit (float, linear: state a linear `colour`) RGB and
grey; 8 and 16-bit CMYK and Lab. CMYK goes through the file's CMYK ICC
profile, else the ICC profile `colour` states, else it is refused by
`colour`; Lab is read against D50. CMYK and Lab pictures are converted to
linear PixlRGB (perceptual with black point compensation for CMYK) and blend
as RGB, not in their own channels. A 16 or 32-bit document's layers are in its
`Lr16` or `Lr32` block. `convert`'s flat decode composites 8-bit RGB and grey
layers only, and reads a file without layers at any depth.

**Masks.** The user mask and the vector mask (`vmsk`, `vsms`: its path as a
`PathLiteral` filled by `VectorFill`, even-odd within a shape), each with its
density (`PlaneCurve`) and feather (`PlaneBlur`). They shape the layer's
effects unless the file says they hide them.

**Fill opacity** thins the layer's paint, not its effects. In the eight modes
where Photoshop's fill differs from opacity it is taken as opacity, and noted.

**Blend If.** A `BlendRange` per channel stated: this layer's and the
underlying picture's values in `blend_space`, composite grey as
`0.3 R + 0.59 G + 0.11 B`. RGB and grey files; not on adjustments or
pass-through groups.

**Knockout.** The layer replaces, inside its shape, what lies below with its
paint over what it cuts to: what is below its pass-through group (shallow),
else transparency (a Background layer is not told apart). Not with effects.

**Fill layers** (`SoCo`, `GdFl`, `PtFl`) are `PaintFill`s over the canvas,
shaped by their masks. One PIXL cannot paint is drawn from the pixels the file
keeps beside it, and noted.

**Effects** (`lfx2`, `lmfx`) as [layer styles](graph.md): drop shadow, outer
and inner glow, inner shadow with no distance (the inner glow's sum), inner
bevel, colour, gradient and pattern overlay, stroke. A size or feather of `s`
pixels is a Gaussian of sigma `s / 2` (CSS Backgrounds 3; Photoshop publishes
none). Effects are laid as Normal, gradients mix in light with straight stops,
a linear gradient's line is CSS Images 3's and a radial one reaches half of it.
Noted and not applied: other blend modes, spread and choke, noise, contours,
midpoints, soften, bevel depth and altitude, shape strokes. Noted and left out:
satin, an inner shadow with a distance, other bevel styles, glows from the
centre or of a gradient, noise gradients, angle, reflected and diamond ones,
transparency stops, patterns other than 8-bit grey or RGB without alpha.

**Text and smart objects** stay their pixels, and the notes say so.

## glTF

[scene.md](scene.md): `lower::gltf` builds a scene graph (meshes, TRS tree,
core metallic-roughness materials, cameras, punctual lights, one animation),
with a skipped report.
