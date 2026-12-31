# DNG

Up: [index](index.md). Related: [develop](develop.md), [camera colour](camera-colour.md), [geometry](../geometry/index.md) (`lens`), [convert](../convert/index.md).
Full docs: docs/engine/dng.md. Example tests: bindings/node/__test__/raw.test.mjs (`dngLensCorrection`), tests/dng.rs.

PIXL reads DNG 1.7.1 with its own reader (strips and tiles, lossless/lossy JPEG, deflate, JPEG XL tiles, floats, interleaved fields, every level and colour tag), runs OpcodeList1 and 2 on the mosaic, translates OpcodeList3 into a lens correction, and writes DNGs from any RAW plus linear DNGs of a rendered frame. Don't parse TIFF tags or run opcodes yourself.

## Reading a DNG: the opcode lists

Use: `DngOpcodes { list1, list2 }` (bindings/node/types.d.ts), `OpcodeUse` `'Apply'` | `'Skip'` (src/request.rs), `SourceInfo.dng` (`DngInfo`, `DngGeometry`, `DngOpcode`), `DngOpcodeLine` (bindings/node/types.d.ts).

A DNG is developed like any RAW (`input: 'Raw'`, a `RawMode`: [develop.md](develop.md)); `dng_opcodes` on `Develop` and `Scene` says whether OpcodeList1 and 2 (bad pixels, gain maps, deltas, trims) run on the mosaic. A camera format ignores it. Every opcode gets a report line saying what ran and why anything did not.

```js
raw: { Scene: { /* ...develop.md */ dng_opcodes: { list1: 'Apply', list2: 'Apply' } } },
// report.render.nodes: the develop's detail line says which opcodes ran
```

Traps:
- The value maps (MapTable, MapPolynomial) run under `'Skip'` too: they say what the stored values mean (an Adobe lossy DNG renders magenta without them).
- An opcode PIXL cannot run on the mosaic, or one from a DNG version past 1.7.1, is refused by `raw.dng_opcodes.list1` / `list2` naming it, unless the file marks it optional (then skipped, the line says why). `'Skip'` avoids it.
- OpcodeList3 (lens warps, vignetting) is never run by a develop. Translate it: [below](#opcodelist3-as-a-lens-correction).
- PIXL reads every DNG itself; LibRaw never sees one. A BackwardVersion above 1.7, staggered CFAs and signed or 32-bit integer samples are refused by name.

## OpcodeList3 as a lens correction

Use: `dngLensCorrection` (bindings/node/lib.d.ts), `DngLensSuggestion { lens, lines }`, `LensCorrection` (bindings/node/types.d.ts).

Pure, synchronous, advisory: it reads the `SourceInfo` `probe` returned and the `RawMode` the picture will be developed with (its crop, resolution and opcode lists place the frame) and returns the `LensCorrection` that applies OpcodeList3 to that frame, with a line per opcode. `outside` and `resampler` come back `null` for you to name.

```js
const { report: info } = await pixl.probe({ source: { Path: '/photos/PXL_0001.dng' } })
const { report: suggestion } = await pixl.dngLensCorrection({ info, raw }) // the same raw the convert sends
// outside: what the warp leaves at the edges, yours to name (../geometry/index.md)
const lens = suggestion.lens && { ...suggestion.lens, outside, resampler: 'Lanczos3' }
await pixl.convert({ /* ...the rest of the request: ../convert/index.md#the-whole-request */ input: 'Raw', raw, lens })
```

Traps:
- `lens` is `null` when the list states nothing to correct; identities are reported in `lines`, not carried.
- Refused: a source that is not a DNG (`InvalidRequest` on `source`), `raw: 'EmbeddedPreview'` (`raw`), and an opcode the file requires that a `LensCorrection` cannot carry (`Unsupported "dng lens correction"`). The engine never drops an opcode; to accept the loss, remove it from `info.dng.opcode_list3` yourself and call again.
- Pass the develop you will actually send: a different crop or resolution moves the optical centre.

## Writing a DNG from any RAW

Use: `Encode` `{ Dng: { compression, embed_original, preview, thumbnail, crop, apply_scaling, predictor, index } }`, `DngCompression` (src/request.rs), `DngWritten` (bindings/node/types.d.ts).

A container rewrite: the mosaic is copied, never developed. From any camera format (or a DNG), with the matrices, as-shot neutral, EXIF, MakerNote (as DNGPrivateData) and optionally the original file embedded.

```js
await pixl.convert({
  /* ...the rest of the request: ../convert/index.md#the-whole-request */
  source: { Path: '/photos/IMG_0042.CR2' }, sink: { Path: '/out/IMG_0042.dng' },
  input: 'Raw', raw: null,
  resize: 'None', pixel: { depth: null, channels: null }, grade: null,
  color: 'Preserve',
  metadata: { exif: true, icc: false, xmp: false, iptc: false },
  encode: {
    Dng: {
      compression: 'Lossless',        // 'Uncompressed' | 'Lossless' | { JxlLossless: { effort, interleave } }
      embed_original: false, preview: true, thumbnail: true,
      crop: 'None',                   // 'None' stores the whole sensor; 'ActiveArea' | 'Best'
      apply_scaling: false, predictor: 1, index: 0,
    },
  },
})
```

Traps:
- `raw` must be `null`, `resize` `'None'`, `pixel` keep, `grade` `null` (`raw`, or `Unsupported` naming the operation). `Master` is refused (`color`).
- `{ JxlLossless: { effort, interleave } }`: `effort` is 2 to 9 in the engine (src/request.rs, `encode.compression.effort`; libjxl's effort 1 corrupts memory on 16-bit grey). docs/engine/dng.md still says 1 to 9. `interleave` 1 stores the mosaic as it lies and is the only layout stated safe for other readers; above 1 it must be the CFA's repeat (2 Bayer, 6 X-Trans).
- LibRaw does not read a JPEG XL DNG (PIXL's reader does). For other tools, use `'Lossless'`.
- `predictor` is checked (1 to 7) even where unused. A float frame is uncompressed only (`encode.compression`).
- A multi-frame file (pixel shift, dual pixel) needs `index` naming the frame; past the last is refused by `encode.index`.
- DNG to DNG keeps the opcode lists only when the stored area and scaling are unchanged (`encode.crop`, `encode.apply_scaling`); `embed_original` on a DNG with none is refused.
- A camera with no colour matrix is refused (`encode`). A CR3's MakerNote does not travel (the sink's detail line says so).

## A linear DNG of the rendered frame

Use: `Encode` `{ LinearDng: { compression } }`, `LinearDngCompression` `'Uncompressed'` | `{ Lossless: { predictor } }` | `'Deflate'` (src/request.rs).

Every edit baked in, stored as LinearRaw for another raw editor: three channels, 16-bit or float, in linear light.

```js
await pixl.convert({
  /* ...the rest of the request: ../convert/index.md#the-whole-request */
  input: 'Raw', raw: { Scene: { /* develop.md */ } },
  pixel: { depth: 'F32', channels: null },
  color: { ConvertTo: { to: 'LinearPixlRgb', intent: 'RelativeColorimetric', black_point_compensation: false, gamut: 'Clip' } },
  encode: { LinearDng: { compression: 'Deflate' } },
})
```

Traps:
- The output must be linear light in Rec.709, Rec.2020 or P3 primaries, or linear PixlRGB; anything else is refused by `color` (`Master` included). `'LinearSrgb'`, `'LinearDisplayP3'` and `'LinearPixlRgb'` qualify.
- `Lossless` stores 16-bit samples and `Deflate` floats; a `pixel.depth` that disagrees is refused by `encode.compression`.
- A float frame brighter than 1 is stored scaled down by a power of two with that as BaselineExposure: exact, nothing clipped.
