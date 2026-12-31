# Analysis: asking before converting

Up: [SKILL.md](../../SKILL.md). Related: [convert](../convert/index.md), [colour](../colour/index.md), [raw](../raw/index.md), [grade](../grade/index.md), [geometry](../geometry/index.md) (the other pure advice calls).
Full docs: docs/engine/surface.md (The surface, The calls that do not touch bytes), docs/integration.md (section 4.1). Example tests: bindings/node/__test__/smoke.test.mjs, tests/suggest.rs.

PIXL already reads what a file is, what its pixels look like and what encoding it was made with, and answers "what would this edit need" without rendering. These calls only report: the engine never acts on their answers. Every "Auto" decision made from them is yours.

- [measure.md](measure.md): the `Measure` node and `convert`'s `measure`: histograms, clipping, noise, scopes.
- [mask-measure.md](mask-measure.md): the `MaskMeasure` node: a mask's shape, agreement and depth edges.

## probe: what is this file?

Use: `probe` (bindings/node/lib.d.ts), `SourceInfo`, `RawPreview`, `CameraColourInfo` (bindings/node/types.d.ts; all fields in src/request.rs `SourceInfo`).

`probe({ source })` reads the container, never the pixels, and returns `SourceInfo`: `input` (the decoder to name), `format`, `width`, `height`, `channels`, `depth`, `bits`, `bytes`, `has_exif`/`has_icc`/`has_xmp`/`has_cicp`/`has_iptc`, `color` and `color_source` (`'IccProfile' | 'Cicp' | 'Assumed'`), `is_hdr`, `peak_nits`, `orientation` (still to apply) and `exif_orientation`, `gain_map`, the per-format records `jpeg`/`heif`/`png`/`webp`/`jxl`/`tiff`, and for a RAW `is_raw_mosaic`, `raw_cfa`, `as_shot_white`, `camera_profile`, `camera_colour`, `dng`, `raw_previews`, `lens`.

```js
const { report: info } = await pixl.probe({ source: { Path: path } })
const request = {
  input: info.input,                          // never from the file extension
  raw: info.input === 'Raw' ? chosenRawMode : null,   // ../raw/index.md
  gain_map: info.gain_map ? 'Base' : null,    // required exactly when there is one: ../colour/index.md
  /* ...the rest of the request: ../convert/index.md#the-whole-request */
}
```

Traps:
- Always `probe` first and take `input` from it. Routing by extension is the mistake `FormatMismatch` exists to catch (a `.jpg` that is a HEIC).
- `probe` takes a path only in Node, and caps nothing: pass `limits` on the `convert` that decodes ([limits](../convert/index.md#limits)).
- `color_source: 'Assumed'` means the file said nothing about its colour; anything colour-managed downstream is advisory. `is_hdr` decides whether `hdr`, `ToneMap` or `Master` is needed: [colour](../colour/index.md).
- A RAW's `width`/`height` are its upright developed frame; its previews' sizes are in `raw_previews` (size a thumbnail from those).
- `lens` is what the file records about the lens; it is reported, never applied ([geometry](../geometry/index.md)).

## suggestEncode: match the source's encoding

Use: `suggestEncode` (bindings/node/lib.d.ts), `Encode` (bindings/node/types.d.ts).

`suggestEncode({ info, threads })` reads no file: it turns `probe`'s per-format record into an `Encode` that matches every parameter that changes the pixels, and takes the smallest output for the rest (PNG compression, JXL effort, AVIF speed, WebP method). PNG and TIFF match exactly; JPEG when its tables are the standard ones scaled; lossless WebP and JXL match.

```js
let encode
try {
  encode = (await pixl.suggestEncode({ info, threads: 4 })).report // e.g. { Jpeg: { quality: 87, subsampling: 'Quarter', ... } }
} catch (e) {
  if (e.code !== 'Unsupported') throw e
  encode = askUser(e.message) // the message names the field to set (encode.quality, encode.distance)
}
```

Traps:
- HEIC, AVIF, lossy WebP and lossy JXL do not record their quality: `Unsupported` (operation `suggest_encode`), naming the field. Don't guess a quality; ask or use a preset.
- A JPEG with custom quantisation tables is refused too (its quality is not a number PIXL can write back).
- A HEIC's suggestion is `Avif` (PIXL never writes HEIC); a RAW's refusal points at `Dng`.
- The engine never calls it, and `convert` never compares its output with the source: whether re-encoding is worth it is the caller's judgement.

## whiteBalanceFromPixel: the eyedropper

Use: `whiteBalanceFromPixel` (bindings/node/lib.d.ts), `Rgb`, `GradeSpace`, `WhiteBalance` (bindings/node/types.d.ts).

`whiteBalanceFromPixel({ rgb, space })` reports the `{ temperature_kelvin, tint }` under which `rgb` (stated in `space`) is neutral: the values for a `WhiteBalance` grade op. Never applied by the engine.

```js
// A pixel the user clicked on an sRGB preview.
const { report: wb } = pixl.callSync('white_balance_from_pixel', { rgb: { r: 0.8, g: 0.6, b: 0.4 },
  space: { Encoded: { space: 'Srgb', intent: 'RelativeColorimetric', black_point_compensation: false } } })
// Grey-world instead: a Measure's channel_mean, which is linear.
const [r, g, b] = stats.channel_mean
const grey = pixl.callSync('white_balance_from_pixel', { rgb: { r, g, b }, space: 'LinearWorking' }).report
```

Traps:
- State the space the sample is actually in: a value read off an sRGB preview is `Encoded` sRGB, not `'LinearWorking'`.
- Black, a non-finite value, or a saturated colour no white within 1667–25000 K and ±0.1 Δuv makes neutral is refused by `rgb`; a grey `space` by `space`. Tell the user to click something neutral.
- Put the answer into a `WhiteBalance` op yourself: [grade](../grade/index.md). A RAW's as-shot white is `probe`'s `as_shot_white`: [raw](../raw/index.md).
