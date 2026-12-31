# Colour policies: Preserve, Assign, ConvertTo

Up: [index](index.md). Related: [hdr](hdr.md), [master](master.md), [convert](../convert/index.md), [errors](../node/index.md).
Full docs: docs/engine/colour.md (Colour, PixlRGB), docs/integration.md 4.2. Example tests: bindings/node/__test__/smoke.test.mjs, tests/pixlrgb.rs, tests/profile_ingest.rs.

PIXL carries a source's description through, retags it, or converts through Little CMS (with analytic fast paths that give Little CMS's own bytes). Don't run your own ICC transform before or after `convert`.

## Preserve, the fast path

Use: `ColorPolicy` `'Preserve'` (src/color/mod.rs).

Pixels untouched, the source's own description (ICC or CICP) written to the output. Where nothing moves a pixel, no colour engine runs at all. An HDR source into an HDR-capable sink (AVIF, JPEG XL, PNG) stays HDR.

```js
await pixl.convert({
  /* ...the rest of the request: ../convert/index.md#the-whole-request */
  color: 'Preserve',
  metadata: { exif: true, icc: true, xmp: true, iptc: true },
})
```

Traps:
- `metadata.icc: false` writes no ICC profile, so a reader falls back to its own default. Keep it `true`; `Master`, a written gain map and `Encode::Pixels` refuse it (`metadata.icc`).
- A PQ/HLG source into an SDR-only sink (JPEG, WebP, an integer TIFF) is `Unsupported` naming the transfer: [hdr.md](hdr.md#tonemap-hdr-down-to-sdr-or-to-another-peak).
- A PQ/HLG source that is graded, resized in linear light or rotated needs `hdr`: [hdr.md](hdr.md#working-on-an-hdr-source-hdr).
- A RAW `Scene` frame is linear PixlRGB, so `Preserve` into 8 bits is refused by `pixel.depth`: use `Master` or `ConvertTo` ([raw](../raw/index.md)).

## Assign: retag without touching pixels

Use: `ColorPolicy` `Assign { to }` (src/color/mod.rs), `ColorSpaceRef` (bindings/node/types.d.ts).

For a file whose tag lies or is missing. The pixels are the same bytes; the output says `to`. It never reads the embedded profile, so it is also the way past an embedded profile PIXL refuses ([index](index.md#colour-is-resolved-never-assumed)).

```js
color: { Assign: { to: 'DisplayP3' } },
```

Traps:
- `Assign` does not convert. To make P3 pixels into sRGB pixels use `ConvertTo`.
- `Assign` to `'Rec2100Pq'`/`'Rec2100Hlg'` makes an HDR source of the pixels; grading it then needs `hdr` ([hdr.md](hdr.md#working-on-an-hdr-source-hdr)).
- A RAW `Develop` with `calibrate: false` gives camera RGB with no space; every policy but `Assign` is refused by `raw.calibrate` ([raw](../raw/index.md)).

## ConvertTo: transform through Little CMS

Use: `ColorPolicy` `ConvertTo { to, intent, black_point_compensation, gamut }`, `RenderingIntent`, `ConvertGamut`, `MasterReach` (src/color/mod.rs).

`intent` is `'Perceptual'`, `'RelativeColorimetric'`, `'Saturation'` or `'AbsoluteColorimetric'`; every field is required. `to` is a built-in space or a profile's bytes. `gamut` is `'Clip'` (the ICC move: a channel past the target clips, and hue shifts) or `{ Compress: { reach: 'Measured' } }`, the master's gamut compression toward the target. Non-colours are guarded, then colours past a knee set by the picture's reach are eased in at their own luminance and hue, so a picture that fits moves nothing. The `color/gamut` node's report line gives the measured reach; state it as `{ Stated: r }` for a region.

```js
const fs = require('node:fs')

color: { ConvertTo: { to: 'Srgb', intent: 'RelativeColorimetric', black_point_compensation: true, gamut: { Compress: { reach: 'Measured' } } } },
// a printer or a custom space: the ICC file's bytes as an array of numbers
color: { ConvertTo: { to: { Icc: [...fs.readFileSync('/profiles/press.icc')] }, intent: 'Perceptual', black_point_compensation: true, gamut: 'Clip' } },
```

Traps:
- `'Rec2100Pq'` and `'Rec2100Hlg'` have no ICC form and are never a `ConvertTo` target. Into HDR use `Expand` or `ToneMap`; out of it `ToneMap` ([hdr.md](hdr.md)).
- `Compress` needs a three-channel output and a target with RGB primaries: a grey output, `{ Icc }` and the log spaces are refused by `color.gamut`, and so is a region with `'Measured'`.
- `Compress` leaves a channel above 1 at a luminance below white to the output's clip, as the master's SDR way out does.
- PixlRGB targets need 16 bits or floats ([index](index.md#pixlrgb-the-working-space)).
- `{ Icc: [...] }` takes a plain number array, not a `Buffer`. See the JSON shape in [node](../node/index.md).

## Colour space names

Use: `ColorSpaceRef` (bindings/node/types.d.ts; the full list in src/color/mod.rs and bindings/agent/manifest/engine.schema.json).

`'Srgb'`, `'LinearSrgb'`, `'DisplayP3'`, `'LinearDisplayP3'`, `'AdobeRgb'`, `'Rec2020'`, `'PixlRgb'`, `'LinearPixlRgb'`, `'Rec2100Pq'`, `'Rec2100Hlg'`, `'GenericGray22'`, `{ Icc: number[] }`, and the grading-only `'AcesCct'`, `'DavinciIntermediate'`, `'PixlLog'`.

Traps:
- bindings/node/types.d.ts lists `ColorSpaceRef` without `'LinearDisplayP3'` and the three log spaces; the engine accepts them (src/color/mod.rs). Widen the type in TypeScript rather than avoid them.
- `'PixlRgb'` is PixlRGB with a 2.2 curve; `'LinearPixlRgb'` is the working space itself.
- Grey pixels whose space is an RGB one are described by a grey profile with that space's curve; `'GenericGray22'` names a grey space directly.

## Resampling in linear light

Every resize runs in linear light with premultiplied alpha; there is no field for it. The resize itself: [convert](../convert/pixels.md).

## CICP and the YCbCr matrix

Use: `SourceInfo.has_cicp` (bindings/node/types.d.ts).

AVIF and JPEG XL write CICP natively; PNG gets a `cICP` chunk (and `cLLI`); other sinks get an equivalent ICC profile. JPEG XL holds one description: with both, the profile is written and `cicp_written` is `false`.

Traps:
- The AVIF YCbCr matrix is an encoder field the caller states (`encode.Avif.matrix`), never taken from the source: [convert](../convert/index.md).
- TIFF has no place for CICP. A PQ/HLG frame never goes into an integer TIFF; use PNG, JPEG XL, AVIF or `Pixels` ([hdr.md](hdr.md#light-levels-and-what-the-sink-writes)).
