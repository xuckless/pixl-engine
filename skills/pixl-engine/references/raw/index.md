# RAW

Up: [SKILL.md](../../SKILL.md). Related: [colour](../colour/index.md), [ai](../ai/index.md) (the learned demosaic and denoisers), [geometry](../geometry/index.md) (lens), [analysis](../analysis/index.md) (`probe`), [convert](../convert/index.md).
Full docs: docs/engine/raw.md, docs/engine/dng.md, docs/integration.md 4.4. Example tests: bindings/node/__test__/raw.test.mjs, tests/raw_scene.rs, tests/raw_sensors.rs, tests/dng.rs, tests/dcp.rs, tests/raw_demosaic_noise.rs.

PIXL reads every camera RAW (LibRaw 0.22.2 for camera formats, its own DNG 1.7.1 reader for DNG) and does everything after the decode itself: scaling, white balance on the mosaic, highlight reconstruction, demosaic (PPG, Markesteijn, AHD or a model), camera colour (the file's, a stated profile, PIXL's own fits, a DCP), the embedded preview, DNG writing and noise reading. Don't shell out to dcraw/LibRaw or develop in JS.

- [develop.md](develop.md): `RawMode` (`Scene`, `Develop`, `EmbeddedPreview`), resolution, highlights, the demosaic choice, regions of a model develop.
- [camera-colour.md](camera-colour.md): `CameraColour` (`Container`, `Stated`, `Pixl`, `Dcp`), `readCameraProfile`, the as-shot white.
- [noise.md](noise.md): `RawNoise`, `MosaicNoise`, the mosaic denoiser and a model's noise map.
- [dng.md](dng.md): reading DNG (opcode lists), `dngLensCorrection`, `Encode::Dng` and `Encode::LinearDng`.

## raw is required exactly when the RAW is developed

Use: `ConvertRequest.raw`, `RawMode` (src/request.rs; bindings/node/types.d.ts), `input: 'Raw'` (`InputFormat`, src/request.rs).

Every RAW, DNG included, has `input: 'Raw'`. A RAW going to any pixel format needs `raw`; a RAW going to `Encode::Dng` (a container rewrite) and every non-RAW source refuse it. A master-cache render states the original's `raw`.

| You want | `raw` | Page |
| --- | --- | --- |
| An editor's master, headroom kept, floats | `{ Scene: {...} }` | [develop.md](develop.md#scene-the-editors-develop) |
| A display-ready 16-bit render, clamped | `{ Develop: {...} }` | [develop.md](develop.md#develop-a-clamped-display-render) |
| A fast thumbnail from the camera's JPEG | `'EmbeddedPreview'` | [develop.md](develop.md#embeddedpreview-the-cameras-own-jpeg) |
| The mosaic in a DNG | `null`, with `encode: { Dng: {...} }` | [dng.md](dng.md#writing-a-dng-from-any-raw) |

Traps:
- `raw: null` on a RAW to JPEG is `InvalidRequest` on `raw`; a `raw` on a JPEG is too. There is no default develop.
- `input` is `'Raw'` for a `.dng` too. A wrong `input` is `FormatMismatch`: take it from `probe` ([analysis](../analysis/index.md)).

## What probe tells you about a RAW

Use: `probe` (bindings/node/lib.d.ts), `SourceInfo` (`is_raw_mosaic`, `raw_cfa`, `camera_colour`, `camera_profile`, `as_shot_white`, `raw_previews`, `dng`, `lens`, `exif_orientation`), `CameraColourInfo`, `RawPreview`, `DngInfo` (bindings/node/types.d.ts).

```js
const { report: info } = await pixl.probe({ source: { Path: '/photos/IMG_0042.CR3' } })
info.raw_cfa          // 'Bayer' | 'XTrans' | null: which learned demosaic fits
info.camera_colour    // { form, make, model, pixl_versions, pixl_camera, as_shot_white } or null
info.camera_profile   // the file's own colour as a CameraProfile, or null
info.raw_previews     // [{ format, width, height, orientation, bytes, decodable, reducible }]
info.dng              // DngInfo for a DNG, else null
```

Traps:
- A RAW is reported upright: `orientation` 1 and `width`/`height` turned, the camera's value in `exif_orientation`. Every analysis sees that upright frame; don't rotate coordinates yourself.
- `info.as_shot_white` is the file's white; under PIXL's camera colour use `info.camera_colour.as_shot_white` ([camera-colour.md](camera-colour.md)).

## Files PIXL refuses

Use: `PixlError` codes `Unsupported`, `Decode` ([node](../node/index.md)).

Refused by name before a photosite is decoded (`Unsupported "raw decode"`): Foveon, Fujifilm SuperCCD, Phase One IIQ, sRAW/mRAW, floating-point camera formats, compressions LibRaw cannot decode. A file holding several frames (pixel shift, burst, dual pixel) is `Unsupported "raw frames"`, never cut to its first frame. A file cut short or corrupt is `Decode`.

Traps:
- Show these as "this file is not supported"; don't retry with another mode. `'EmbeddedPreview'` still works on a multi-frame file, and `Encode::Dng.index` writes one frame of it ([dng.md](dng.md#writing-a-dng-from-any-raw)).
- `Scene` refuses a four-colour or monochrome sensor and a linear DNG (`raw`); `Develop` takes them.
- A RAW decode is cancellable inside LibRaw's unpack (CR3 and compressed RAF finish their unpack first) and reports progress per band: [node](../node/index.md).
