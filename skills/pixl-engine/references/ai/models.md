# The model packages: `@xuckless/pixl-models`

Up: [index](index.md). Related: [sessions](sessions.md), [enhance](enhance.md), [segment](segment.md), [prompt](prompt.md), [node](../node/index.md).
Full docs: bindings/models/README.md, bindings/models/roster.json (`$comment`, `host`), docs/ai/roster.md. Example tests: bindings/models/__test__/index.test.mjs, tests/models_manifest.rs.

The package is the roster as data plus a resolver: each entry's engine request type with its holes, pinned files (SHA-256, size), licence and provenance. `ref()` fills the holes; it loads nothing and picks nothing. Don't copy a ref's JSON into your code or write tensor names by hand: take it from `ref()`.

## Install the models you offer

Use: `manifest`, `ModelEntry`, `directory` (bindings/models/index.d.ts).

Each model is its own package, `@xuckless/pixl-model-<id>`, at its own content version (`ModelEntry.version`); `@xuckless/pixl-models` moves with the engine and names the version its tests ran.

```sh
npm i @xuckless/pixl-models @xuckless/pixl-model-u2netp @xuckless/pixl-model-pixl-enhance-v1
```

| id | kind | what |
|---|---|---|
| `realesr-general-x4v3`, `realesr-general-wdn-x4v3`, `span-x4-ch48` | upscaler | ×4 (general; weak denoise; fast, clean sources) |
| `drunet-color` | enhancer | denoise to a stated or measured noise level (host value `noise`) |
| `nafnet-sidd-w32` | enhancer | blind real-camera denoise |
| `fbcnn-color-blind` | enhancer | JPEG artefact removal (give it the plain decode, not a `JpegReconstruct`) |
| `nafnet-gopro-w32` | enhancer | motion deblur |
| `pixl-enhance-v1` | enhancer | PIXL's own: artefacts, noise, mild blur; three `levels` |
| `u2netp` | segmenter | subject (plane `subject`) |
| `depth-anything-v2-small` | segmenter | relative depth, `quantity: 'Disparity'` (plane `depth`) |
| `dinov2-s-ade` | segmenter | `sky`, `vegetation`, `water` |
| `selfie-multiclass` | segmenter | `hair`, `body_skin`, `face_skin`, `clothes` |
| `sam2-1-hiera-tiny`, `sam2-1-hiera-base-plus` | prompt_segmenter | box and clicks (encoder + decoder) |
| `migan-512` | inpainter | AI remove |
| `pmrid` | raw_denoiser | RAW denoise on the Bayer mosaic |
| `demosaicnet-bayer`, `demosaicnet-xtrans` | demosaicker | learned demosaic, no noise map |
| `pixl-demosaic-v1-bayer`, `pixl-demosaic-v1-xtrans` | demosaicker | PIXL's own: demosaic and denoise in one |
| `yunet-2023mar` | face_detector | boxes, scores, five keypoints |
| `face-mesh-v2` | face_landmarker | 478 landmarks, part outlines, blendshapes |

Traps:
- An installed package at another version than the manifest's throws `ModelVersionMismatch`: install the version `manifest()[i].version` names, never `latest`.
- In Electron, `directory`/`path` already point into `app.asar.unpacked`; unpack the model packages there (`asarUnpack`), or ONNX Runtime cannot open the file.
- The roster's `retired` and `pending` lists are not offered: `manifest()` lists only shipped models. A retired id is `UnknownModel`.
- bindings/models/README.md's table omits five shipped models (`sam2-1-hiera-base-plus`, `dinov2-s-ade`, `selfie-multiclass`, `yunet-2023mar`, `face-mesh-v2`); `manifest()` is the list.

## Filling a ref

Use: `ref`, `HostValues`, `Where`, `ModelLevel` (bindings/models/index.d.ts); `runtimeLibraryPath` (bindings/node/lib.d.ts).

`ref(id, host, where?)` replaces each `{ $file }` with the installed file's absolute path and each `{ $host }` with `host[key]`. Every entry needs `runtime_library`, `provider` and `session` (what they mean: [sessions](sessions.md#the-modelref)); some need more:

| Model | Extra host keys |
|---|---|
| `drunet-color` | `noise`: `{ Stated: { value: σ/255 } }` or `{ MeasuredNoise: { gain } }` |
| `pixl-enhance-v1` | `conditioning` and `tiling`, both from one entry of its `levels` |

```js
const host = {
  runtime_library: pixl.runtimeLibraryPath(),
  provider: 'Cpu',
  session: { threads: 4, optimisation: 'All', deterministic: true, intra_op_spinning: false, cpu_arena: true, dimensions: [] },
}
const subject = models.ref('u2netp', host)                                  // a ClassSegmenter
const drunet = models.ref('drunet-color', { ...host, noise: { Stated: { value: 8 / 255 } } })
const kept = models.ref('u2netp', host, { dir: '/models/u2netp' })          // files kept elsewhere
```

Traps:
- A missing host value throws `MissingHostValue` with `detail.key` naming it; there is no default. Fix the host object, don't wrap `ref` in a fallback.
- `pixl-enhance-v1`'s `conditioning` and `tiling` come only from its `levels`: the engine cannot tell an untrained value from a trained one. See [enhance](enhance.md#pixl-enhance-v1-levels).
- A ref is the engine's JSON: you may override a field the docs tell you to (a `tiling` fixed for CoreML, a `strength`), but a session made from the old ref no longer matches ([sessions](sessions.md#keeping-a-model-loaded)).
- Prompt and concept segmenters return a bundle (`{ encoder, decoder }`, SAM 3 adds `text_encoder` and `segment`), not one request type: pass each part where [prompt](prompt.md) says.

## Files, licences and notices

Use: `path`, `directory`, `notice`, `dir`, `ModelFile` (bindings/models/index.d.ts).

`path(id, file?, where?)` is one file's absolute path (the entry's first by default); `directory(id, where?)` the folder. `notice(entry)` is the NOTICE text (licence, holder, upstream, training-data caveat, what the tests measured, each file's SHA-256); the licence texts are under `path.join(models.dir, 'licences')`. A file's `dimensions` lists the graph's free input dimensions by name, for `session.dimensions` ([sessions](sessions.md#providers-and-coreml)).

```js
const decoder = models.path('sam2-1-hiera-tiny', 'sam2.1_hiera_tiny.decoder.onnx')
fs.writeFileSync(path.join(licenceDir, 'u2netp-NOTICE.md'), models.notice(models.manifest().find((m) => m.id === 'u2netp')))
```

Traps:
- Show `entry.caveat` and keep the licence texts and NOTICE in your licence screen: most models were trained on data with its own terms (DIV2K is "academic research only").
- A file name not in the entry throws `UnknownFile` with the valid names in `detail.files`.

## On-demand downloads

Use: `onDemand`, `OnDemandEntry`, `notice` (bindings/models/index.d.ts).

`birefnet-lite` (finer cut-out than `u2netp`, segmenter), `efficientsam3-ev-m` and `sam3` (phrase to mask, concept_segmenter) are downloads, never packages. `onDemand()` gives each with `bytes` (show it before downloading), every file with `hosted` (a pinned URL, or `null`) and `sha256`, `licence_texts` and `notice`.

```js
const sam3 = models.onDemand().find((m) => m.id === 'sam3')        // bytes ≈ 1.75 GB
for (const f of sam3.files) await download(f.hosted, path.join(dir, f.name), f.sha256) // yours: check the SHA-256
const bundle = models.ref('sam3', host, { dir })                   // { dir } is required
```

Traps:
- `ref`, `path` and `directory` on an on-demand id without `{ dir }` throw `OnDemandModelNeedsDir`.
- Check every file's SHA-256 yourself before use; keep `licence_texts` (as `LICENSE`, `LICENSE-<name>`) and `notice` (as `NOTICE.md`) beside the files. SAM 3 and EfficientSAM3 are under Meta's SAM License.
- `birefnet-lite`: send it with `provider: 'Cpu'` (CoreML refuses its graph) and only where memory allows (7–8 GB resident on a 1024² run; not on an 8 GB machine).

## Errors

Use: `PixlModelsError` (bindings/models/index.d.ts).

`PixlModelsError` is thrown synchronously, apart from the engine's `PixlError` ([errors](../node/index.md)): `code` is `UnknownModel`, `UnknownFile`, `ModelNotInstalled`, `ModelVersionMismatch`, `MissingHostValue` or `OnDemandModelNeedsDir`, and `detail` says what to change (`detail.ids`, `detail.key`, `detail.expected`).

Traps:
- `ModelNotInstalled` means install the package (or pass `{ dir }`); never fall back to another model id.
