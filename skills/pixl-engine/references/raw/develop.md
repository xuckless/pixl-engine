# Developing a RAW: RawMode

Up: [index](index.md). Related: [camera colour](camera-colour.md), [noise](noise.md), [dng](dng.md), [colour master](../colour/master.md), [ai](../ai/index.md), [grade](../grade/index.md).
Full docs: docs/engine/raw.md (RAW to pixels, the learned demosaic), docs/integration.md 4.4. Example tests: bindings/node/__test__/raw.test.mjs, tests/raw_scene.rs, tests/raw_sensors.rs, tests/raw_demosaic_model.rs, tests/develop_knee.rs.

PIXL develops in bands on the caller's threads (bit-identical at any count, under 2 GB at 100 MP), with white balance on the mosaic, five highlight strategies, PPG/Markesteijn/AHD or a model demosaic, half-size and binned proxies, and the camera's colour. Don't demosaic, white balance or reconstruct highlights yourself.

## Scene: the editor's develop

Use: `RawMode` `{ Scene: { white_balance, highlights, crop, denoise, resolution, colour, dng_opcodes, mosaic_denoise, demosaic } }` (src/request.rs), `RawWhiteBalance`, `Highlights`, `DngCrop`, `RawResolution` (src/request.rs), `SceneDemosaic` (src/raw/demosaic_model.rs), `RawDecode`, `RawDevelop` (src/graph/nodes/pipeline/).

The frame is `F32` linear PixlRGB, nothing clamped: values above 1 are real highlights. It is the RAW master for [Master](../colour/master.md) and for edits into HDR. Every field is required (`null` where it says so):

```js
const raw = {
  Scene: {
    white_balance: 'AsShot',               // or { Stated: { temperature_kelvin: 5200, tint: 0 } }
    highlights: 'InpaintOpposed',          // 'Clip' | 'Unclipped' | 'Blend' | 'InpaintOpposed' | 'Diffused'
    crop: 'Best',                          // 'None' | 'ActiveArea' | 'Best' (the camera's default crop)
    denoise: null,                         // or { luminance, luminance_detail, color, color_detail, reach }: ../grade/index.md
    resolution: 'Full',                    // 'Cell' (one pixel per CFA cell) | { Binned: { factor } }
    colour: 'Container',                   // camera-colour.md
    dng_opcodes: { list1: 'Apply', list2: 'Apply' },  // a camera format ignores it: dng.md
    mosaic_denoise: null,                  // noise.md
    demosaic: 'Classic',                   // 'Ahd' | { Model: ... } (below)
  },
}
await pixl.convert({
  /* ...the rest of the request: ../convert/index.md#the-whole-request */
  input: 'Raw', raw,
  pixel: { depth: 'F32', channels: null },
  encode: { Tiff: { compression: 'Deflate' } },
  color: 'Preserve',                        // a float TIFF in linear PixlRGB
})
// graph: RawDecode -> RawDevelop; the develop's internal RawReport is currently not copied
// into NodeReport.detail (the old ConvertReport.raw field is gone).
```

Traps:
- `demosaic` and `mosaic_denoise` are required fields of `Scene` (src/request.rs); docs/integration.md 4.4's example leaves both out and would be refused. Send `'Classic'` and `null`.
- `Preserve` keeps linear PixlRGB, so an 8-bit output is refused by `pixel.depth`. For a JPEG use `Master` ([colour master](../colour/master.md)) or `ConvertTo`.
- `white_balance: 'AsShot'` on a file with no recorded white is refused by `raw.white_balance`; so is a stated white the camera cannot balance for.
- `'Ahd'` is Bayer only and `Full` only (`raw.demosaic`); X-Trans gets Markesteijn from `'Classic'`.
- `resampler: 'Ai'` is refused. An enhance chain is accepted only when every step is a `Model` step in `PixlRgb` ([ai](../ai/index.md)); docs/engine/raw.md still says it is refused.
- Scene's wavelet `denoise` runs on the upright frame after the demosaic and measures the whole frame's noise; for a RAW denoise on the mosaic see [noise.md](noise.md#the-mosaic-denoiser).

## Highlights and resolution

Use: `Highlights`, `RawResolution` (src/request.rs).

`'Clip'` clamps at 1.0; `'Unclipped'` leaves values alone; `'Blend'` is dcraw's blend; `'InpaintOpposed'` is darktable's opposed inpaint on the mosaic; `'Diffused'` rebuilds a clipped channel from colour carried in from any distance. `'Full'` demosaics; `'Cell'` is one pixel per CFA cell (2 x 2 Bayer, 3 x 3 X-Trans), no demosaic; `{ Binned: { factor } }` one pixel per `factor x factor` block, `factor` a multiple of the cell side in `1..=64` (`raw.resolution.factor`).

Traps:
- A `Binned` frame's noise is not the export's: judge noise reduction and sharpening on a `Cell` or `Full` proxy.
- `Cell` and `Binned` refuse `'Ahd'` and a model demosaic (`raw.demosaic`), and `Develop` with `demosaic: false` refuses them (`raw.resolution`).

## A learned demosaic

Use: `SceneDemosaic` `{ Model: DemosaicModel }`, `DemosaicModel { model, cfa, input, output, tiling, encoding, noise }`, `DemosaicNoise`, `DemosaicModelReport` (src/raw/demosaic_model.rs), `ref` (bindings/models/index.d.ts).

`pixl-demosaic-v1-bayer` / `-xtrans` demosaic and denoise in one, told the frame's noise; `demosaicnet-bayer` / `-xtrans` demosaic only. Get the whole `DemosaicModel` from the models package, never write it by hand; installing models and filling `host`: [ai](../ai/index.md).

```js
const models = require('@xuckless/pixl-models')
const { report: info } = await pixl.probe({ source: { Path: path } })
const id = info.raw_cfa === 'XTrans' ? 'pixl-demosaic-v1-xtrans' : 'pixl-demosaic-v1-bayer'
raw.Scene.demosaic = { Model: models.ref(id, host) }   // host: ../ai/index.md
raw.Scene.mosaic_denoise = null                        // the model denoises itself
```

Traps:
- The model's filter must be the file's (`raw.demosaic.cfa`): pick by `info.raw_cfa`. Needs `resolution: 'Full'` and an area of at least 52 or 60 photosites a side.
- Without the `enhance` feature it is `NotImplemented` (`hasEnhance()`: [node](../node/index.md)). A caller's `ModelSession` for the same `ModelRef` serves it and saves the load.
- Its noise reading is part of the ref (`noise: { Map: { noise: 'MeasuredGreenFloor' } }` for PIXL's own); to state a stored one: [noise.md](noise.md#telling-a-model-the-noise).
- A `region` with a model demosaic, `Full`, no `denoise` and no enhance chain runs only the model windows under it, and is the full render cut to the bit. With `denoise` or a chain the whole frame develops.
- Progress during a model develop counts model windows (it ends at the report's `tiles`), not bands.

## Develop: a clamped display render

Use: `RawMode` `{ Develop: { scaling, demosaic, white_balance, calibrate, srgb_gamma, crop, resolution, colour, dng_opcodes } }` (src/request.rs).

A 16-bit display render in six toggles; with every toggle on it is `Scene` then sRGB to a code where nothing clips, with a soft highlight knee from 0.8 so nothing clips hard.

```js
raw: {
  Develop: {
    scaling: true, demosaic: true, white_balance: true, calibrate: true, srgb_gamma: true,
    crop: 'Best', resolution: 'Full', colour: 'Container',
    dng_opcodes: { list1: 'Apply', list2: 'Apply' },
  },
},
color: { Assign: { to: 'Srgb' } },           // 'LinearSrgb' with srgb_gamma: false
```

Traps:
- A RAW file states no colour, so `Preserve` is refused by `signal.space`: state the develop's own with `Assign`.
- It clamps at 1.0 and its knee drifts bright orange and skin toward yellow. For headroom or exact highlight hues use `Scene` into `F32`.
- `calibrate: false` leaves camera RGB with no colour space: every policy but `Assign` is refused by `raw.calibrate`. A four-colour sensor needs `calibrate: true`.
- `white_balance` and `calibrate` are independent toggles; turn both on for a normal render.
- A DCP's tables need `Scene` (`raw.colour`).

## EmbeddedPreview: the camera's own JPEG

Use: `RawMode` `'EmbeddedPreview'`, `ConvertRequest.decode_reduce` (`DecodeReduce` `'Half'` | `'Quarter'` | `'Eighth'`), `SourceInfo.raw_previews` (`RawPreview`) (bindings/node/types.d.ts).

The largest preview PIXL can decode, turned upright, sRGB (or the DNG preview's stated space). `decode_reduce` decodes a camera format's JPEG preview at 1/2, 1/4 or 1/8 through the scaled IDCT: the cheapest thumbnail there is.

```js
await pixl.convert({
  /* ...the rest of the request: ../convert/index.md#the-whole-request */
  input: 'Raw', raw: 'EmbeddedPreview', decode_reduce: 'Quarter',
  resize: 'None', color: { Assign: { to: 'Srgb' } },
})
```

Traps:
- No decodable preview is `Unsupported "raw embedded preview"`. Check `raw_previews.some(p => p.decodable)` first.
- `decode_reduce` is refused (never passed over) for a bitmap preview, a lossless JPEG preview and any DNG's preview: check `reducible`.
- The preview is the camera's rendering, not PIXL's colour; it carries the frame's EXIF without Orientation.
