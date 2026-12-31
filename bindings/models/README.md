# @xuckless/pixl-models

The models pixl-engine ships, as data, and where an installed one is.

Each model is its own package, `@xuckless/pixl-model-<id>`, at its own
**content version**: it changes only when the model's files or its request do.
This package moves in step with the engine and says which version of each
model the engine's tests ran. Install the models you offer:

```sh
npm i @xuckless/pixl-models @xuckless/pixl-model-u2netp @xuckless/pixl-model-realesr-general-x4v3
```

```js
const pixl = require('@xuckless/pixl-engine')
const models = require('@xuckless/pixl-models')

const host = {
  runtime_library: pixl.runtimeLibraryPath(),
  provider: 'Cpu',
  session: { threads: 4, optimisation: 'All', deterministic: true, intra_op_spinning: false, cpu_arena: true, dimensions: [] },  // or each file's `dimensions` fixed to a Fixed tile, for CoreML's static_shapes
}
models.manifest()                        // every shipped model: files, licence, provenance, what the tests measured
models.path('u2netp')                    // the installed file's absolute path
const up = models.ref('realesr-general-x4v3', host)   // an UpscalerRef, ready for a request
await pixl.convert({ ...request, enhance: [{ Upscale: up }] })
```

`ref()` fills the manifest's holes: `{ $file }` with the installed file's path,
`{ $host }` with your value — `runtime_library`, `provider`, `session`, and
per-image numbers some models take (`noise` for DRUNet, `quality` for FBCNN
with QF), and, for `pixl-enhance-v1`, the `conditioning` and `tiling` of one
of its `levels` (spread one level into the host values: no other value was
trained). A missing one is a `PixlModelsError` naming it, never a default; an
installed package at another version than the manifest's is
`ModelVersionMismatch`. `{ dir }` points at files kept somewhere else.

| id | kind | role | size |
|---|---|---|---|
| `realesr-general-x4v3` | upscaler | ×4 | 4.9 MB |
| `realesr-general-wdn-x4v3` | upscaler | ×4, weak denoise | 4.9 MB |
| `span-x4-ch48` | upscaler | ×4, clean sources | 1.7 MB |
| `drunet-color` | enhancer | denoise to a noise level | 131 MB |
| `nafnet-sidd-w32` | enhancer | blind denoise (real camera noise) | 117 MB |
| `fbcnn-color-blind` | enhancer | JPEG artifact removal | 144 MB |
| `nafnet-gopro-w32` | enhancer | motion deblur | 69 MB |
| `u2netp` | segmenter | subject mask | 4.6 MB |
| `depth-anything-v2-small` | segmenter | relative depth (disparity) | 50 MB |
| `sam2-1-hiera-tiny` | prompt_segmenter | select by box and clicks (encoder + decoder) | 126 MB |
| `migan-512` | inpainter | AI remove (512²) | 28 MB |
| `pmrid` | raw_denoiser | RAW denoise on the Bayer mosaic (Scene's `mosaic_denoise`) | 4.2 MB |
| `demosaicnet-bayer` | demosaicker | RAW demosaic, Bayer (Scene's `demosaic: { Model }`) | 2.3 MB |
| `demosaicnet-xtrans` | demosaicker | RAW demosaic, X-Trans (Scene's `demosaic: { Model }`) | 1.6 MB |
| `pixl-demosaic-v1-bayer` | demosaicker | PIXL's own: RAW demosaic and denoise in one, Bayer (`noise: MeasuredGreenFloor`) | 50 MB |
| `pixl-demosaic-v1-xtrans` | demosaicker | PIXL's own: RAW demosaic and denoise in one, X-Trans | 112 MB |
| `pixl-enhance-v1` | enhancer | PIXL's own: compression artefacts, noise and mild blur, three `levels` | 88 MB |

Every model's weights are MIT, Apache-2.0 or BSD-3-Clause; the texts are in
`licences/` and in each model's package. PIXL's own (`pixl-*`) are
Apache-2.0, copyright xuckless and PIXL (`licences/pixl.txt`). Most were trained on datasets with
their own terms (DIV2K says "academic research only"); each entry's `caveat`
says what is known, and `docs/ai/roster.md` in the engine repository has the
research.

## For maintainers

`roster.json` is the source. `scripts/pack.mjs --out <dir> [--skip-published]`
lays out the model packages (downloading and SHA-checking every file); the
release workflow publishes the ones the registry does not have, then this
package. Change a model's files or `ref` and bump its `version`.
`tests/models_manifest.rs` in the engine validates every `ref` and holds
`tests/models/fetch.sh` to the same pins; `npm test` here tests the resolver.

**On-demand models** (`on_demand` in the roster: BiRefNet lite, EfficientSAM3,
SAM 3) are downloads, never packages. `onDemand()` lists them with their
size, files, licence texts and NOTICE; `ref`, `path` and `directory` resolve
one only with `{ dir }`. `scripts/pack.mjs --on-demand --from <dir> --out
<dir>` lays each out locally (files SHA-checked, LICENSE, NOTICE.md,
manifest.json) for an upload; it publishes and uploads nothing. SAM 3's and
EfficientSAM3's files are hosted on Hugging Face (PIXL's exports): each file's `hosted` is its resolve
URL at a pinned commit; BiRefNet lite's is onnx-community's byte-identical file (decision 47).
