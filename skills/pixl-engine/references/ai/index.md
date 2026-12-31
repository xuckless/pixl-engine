# AI models

Up: [SKILL.md](../../SKILL.md). Related: [node](../node/index.md), [convert](../convert/index.md), [raw](../raw/index.md), [grade](../grade/index.md), [geometry](../geometry/index.md), [agent](../agent/index.md).
Full docs: docs/engine/enhance-ai.md, bindings/models/README.md, docs/ai/. Example tests: bindings/node/__test__/models.test.mjs, bindings/models/__test__/index.test.mjs, tests/ai.rs, tests/segment.rs, tests/segment_prompt.rs, tests/faces.rs, tests/ai_session.rs.

PIXL runs every model itself: it loads its own ONNX Runtime, normalises and packs the tensors, tiles and cross-fades the windows, checks the graph against your description before a pixel is sent, and returns masks as PNG `Buffer`s. `@xuckless/pixl-models` holds every shipped model's description ready to fill. Don't write an onnxruntime-node pipeline, a tiler or a tensor packer, and don't let code pick a model or a provider at run time: the host states both.

- [models.md](models.md): `@xuckless/pixl-models`: install, the roster, `ref`, files and licences, on-demand downloads.
- [sessions.md](sessions.md): `ModelRef`, the runtime library, providers (CoreML static shapes and cache), `model`, `benchmark`.
- [enhance.md](enhance.md): the enhance chain (`Model`, `Upscale`, `JpegReconstruct`), pixl-enhance-v1's levels, `Resampler` `'Ai'`, the learned demosaic.
- [segment.md](segment.md): the `Segment` analysis (subject, sky, depth, people planes) and `Faces`.
- [prompt.md](prompt.md): the `PromptEmbedding` analysis, `segmentPrompt` (box and clicks), `segmentConcept` (a phrase).

The agent tools and Auto that drive these calls for a language model: [agent](../agent/index.md).

## Where each model goes

Use: `manifest`, `ModelEntry` (bindings/models/index.d.ts), `hasEnhance` (bindings/node/lib.d.ts).

A roster entry's `kind` says which engine type `ref()` returns and so which slot it fills:

| `kind` | `ref()` returns | Goes in | Page |
|---|---|---|---|
| `upscaler` | `UpscalerRef` | `convert`'s `enhance: [{ Upscale: ref }]`, or `resampler: 'Ai'` with `upscaler: ref` | [enhance](enhance.md#upscaling) |
| `enhancer` | `EnhancerRef` | `enhance: [{ Model: ref }]` | [enhance](enhance.md#the-enhance-chain) |
| `demosaicker` | `DemosaicModel` | `raw: { Scene: { demosaic: { Model: ref } } }` | [enhance](enhance.md#the-learned-demosaic), [raw](../raw/index.md) |
| `raw_denoiser` | `RawDenoiserRef` | `raw: { Scene: { mosaic_denoise: { model: ref, noise } } }` | [raw](../raw/index.md) |
| `segmenter` | `ClassSegmenter` | `Segment`'s `segmenter: { Classes: ref }` | [segment](segment.md#planes-segment) |
| `prompt_segmenter` | `{ encoder, decoder }` | `PromptEmbedding`'s `encoder`, `segmentPrompt`'s `decoder` | [prompt](prompt.md#box-and-clicks) |
| `concept_segmenter` | `{ encoder, text_encoder, decoder, segment }` | `PromptEmbedding`, then `segmentConcept` | [prompt](prompt.md#a-phrase-segmentconcept) |
| `inpainter` | `InpainterRef` | `retouch.steps[i]`: `{ Remove: { shape, feather, opacity, context, model: ref } }` | [geometry](../geometry/index.md) |
| `face_detector`, `face_landmarker` | `FaceDetector`, `FaceLandmarker` | `Faces`'s `detector`, `landmarks` | [segment](segment.md#faces) |

```js
const pixl = require('@xuckless/pixl-engine')
const models = require('@xuckless/pixl-models')
if (!pixl.hasEnhance()) throw new Error('this addon has no model path') // every released addon has it
const kind = models.manifest().find((m) => m.id === 'u2netp').kind       // 'segmenter'
```

Traps:
- Without the `enhance` feature every model call rejects `NotImplemented`: check `hasEnhance()` once at start-up ([features](../node/index.md)), never per call.
- A ref in the wrong slot is refused by its field (a ×4 model as a `Model` step: `enhance[i]`; a ×1 session handed to an upscaler: `upscaler.scale`). Read `kind`, never guess from the id.
- A provider that cannot register is an error, never a silent CPU run. Don't catch it and retry on another provider: say what failed and let the user choose.
- Output is bit-identical at any `threads` on one provider, not across providers: every model report's `model` (`{ Onnx: { file, provider, runtime_version } }`) names the provider, so put it in any cache key.
- `Segment`, `Faces` and `PromptEmbedding` refuse an HDR picture (`inputs`): give them the SDR rendition, or for a RAW a `Develop`.
- Errors, cancel, threads and closing sessions work as everywhere else: [node](../node/index.md).
