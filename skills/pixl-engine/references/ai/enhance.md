# Enhance, upscale, JPEG reconstruction, the learned demosaic

Up: [index](index.md). Related: [models](models.md), [sessions](sessions.md), [convert](../convert/index.md), [raw](../raw/index.md), [colour](../colour/index.md), [grade](../grade/index.md).
Full docs: docs/engine/enhance-ai.md ("Enhance", "JpegReconstruct", "Resampler::Ai"). Example tests: tests/ai.rs, tests/ai_exported.rs, tests/ai_pixl_v1.rs, tests/ai_encoding.rs, tests/jpeg_reconstruct.rs.

`convert`'s `enhance` is an ordered chain run straight after decode and orientation, in `f32`, before the region, grade, crop and resize, which all see the enhanced frame. PIXL tiles each model seamlessly, moves the frame into each step's `model_space`, blends `strength`, counts every clip and rounds once at the output. Don't run a model on a decoded file yourself and feed the result back: chain the steps in one request.

## The enhance chain

Use: `convert` (bindings/node/lib.d.ts); `EnhanceStep` (src/request.rs); `EnhancerRef`, `Conditioning`, `ConditionValue`, `ModelSpace` (src/ai/mod.rs).

Three step kinds: `{ Model: EnhancerRef }` (×1: denoise, deblur, artefacts), `{ Upscale: UpscalerRef }` (×s before the grade, like Super Resolution) and `{ JpegReconstruct: … }` (stands in for the decoder; [below](#jpeg-reconstruction)). In the graph, `JpegReconstruct` is a source node and the remaining steps make the `Enhance` node, whose `NodeReport.detail` carries a `ModelStepReport` per step that ran (tiles, clips, timings, provider, `non_finite`). There is no `report.loss` on the graph's `ConvertGraphReport`; a model step synthesises detail.

```js
const nafnet = models.ref('nafnet-sidd-w32', host)
const x4 = models.ref('span-x4-ch48', host)
await pixl.convert({
  /* ...the rest of the request: ../convert/index.md#the-whole-request */
  enhance: [{ Model: { ...nafnet, strength: 0.7 } }, { Upscale: x4 }],
}, { 'models/enhance': model }, { signal })
```

DRUNet takes its noise as a host value: `{ Stated: { value: σ/255 } }`, or `{ MeasuredNoise: { gain } }` (gain × the engine's σ̂ of the whole frame as the model sees it, measured once).

Traps:
- `strength` is in `(0, 1]`; 0 is refused. To remove a step, drop it from the list. An empty list is refused: send `enhance: null`.
- Every step must name the same `runtime_library` (`enhance[i].model.runtime_library`).
- Refused with the chain: `resampler: 'Ai'`, the bitstream copies and RAW → DNG ([convert](../convert/index.md)). `then` on a chain `Upscale` step is refused: the chain's `resize` brings it down.
- A region with a chain is the full render cut, byte for byte; the steps before the last `MeasuredNoise` step and a `JpegReconstruct` still run whole ([regions](../grade/index.md)).
- After the chain, `frame_width`, normalised masks and crops, and `resize` refer to the enlarged frame.

## pixl-enhance-v1 levels

Use: `ModelLevel`, `ref`, `manifest` (bindings/models/index.d.ts).

PIXL's own enhancer (artefacts, noise, mild blur) is one `Model` step under `ModelSpace` `PixlRgb`. Its entry lists the only three settings it was trained on: 0 "Clean up", 1 "Clean up + denoise", 2 "Clean up + denoise + sharpen" (a RAW's "AI sharpening"). Spread one level into the host values; it fills both `conditioning` and `tiling`.

```js
const entry = models.manifest().find((m) => m.id === 'pixl-enhance-v1')
const level = entry.levels.find((l) => l.level === 1)
const e = models.ref('pixl-enhance-v1', { ...host, conditioning: level.conditioning, tiling: level.tiling })
await pixl.convert({ /* ...the rest of the request: ../convert/index.md#the-whole-request */ enhance: [{ Model: { ...e, strength: 1 } }] })
```

Traps:
- Never state another `conditioning` or `tiling` (level 2 at 1024 / 128 leaves seams; its level says 256). The engine cannot tell an untrained value from a trained one.
- Level 0 lifts a perfectly flat black area by up to 8/255; levels 1 and 2 do not.
- On the CPU alone it takes tens of seconds to minutes a photo: ask the user before running it without an accelerator ([sessions](sessions.md#providers-and-coreml)).

## Unbounded and HDR frames

Use: `ModelSpace`, `ModelEncoding` (src/ai/mod.rs).

A frame with values above white goes through the chain only when every step is a `Model` step in `PixlRgb` (`{ PixlRgb: { encoding: { Log: { gain, peak } } } }`, as the pixl-* refs state it): a `RawMode` `Scene` develop, a float file (32-bit TIFF, EXR, JPEG XL), and since 0.22.0 a PQ/HLG source under `Preserve` or an HDR `Assign` with `hdr` stated, which stays HDR ([colour](../colour/index.md)).

Traps:
- On such a frame an `Upscale` or `JpegReconstruct` step is refused by `enhance[i]`, a `Srgb` step by `enhance[i].model_space`: upscale in a second `convert` on a clipped copy.
- A PQ/HLG source under `ToneMap`, `Expand` or `ConvertTo` is `Unsupported "enhance of an hdr source"`: tone map in one conversion, enhance the SDR result in a second.
- `MeasuredNoise` is refused under `PixlRgb`, and `PixlRgb` on an upscaler or inpainter is refused (`upscaler.model_space`, `retouch.steps[i].model.model_space`).
- A graph that pins its space (`pixl.model_space` metadata) refuses a request stating another: keep the roster's `model_space`.

## Upscaling

Use: `UpscalerRef`, `AlphaUpscale` (src/request.rs); `Enhance` (src/graph/nodes/pipeline/enhance.rs).

The graph lowering refuses `resampler: 'Ai'`/`upscaler` (`an AI upscale is an Upscale step in enhance`): use a chain `Upscale` step (`EnhanceStep::Upscale`, scale 2..=4) before the grade, so the rest of the edit sees the enlarged frame. The `Enhance` node's `NodeReport.detail` carries each step's `ModelStepReport` (model, provider, `runtime_version`, tiles, timings, `model_space`, `input_clipped`, `output_clamped`, `non_finite`).

```js
await pixl.convert({ /* ...the rest of the request: ../convert/index.md#the-whole-request */
  enhance: [{ Upscale: { ...models.ref('realesr-general-x4v3', host), scale: 4, then: 'Lanczos3' } }],
  resize: { Scale: { factor: 3 } }, resampler: 'Lanczos3',
})
```

Traps:
- A `Scale` factor other than the model's needs `then`; a chain `Upscale` step's `then` is refused because the request's `resize` brings the frame down.
- `Resampler::Ai` is refused by the graph lowering; it never falls back to Lanczos3.
- On an unbounded HDR frame an `Upscale` step is refused by `enhance[i]` (only `PixlRgb` `Model` steps pass).
- `alpha` is `'Model'` (through the model as grey) or `{ Resample: kernel }`.

## JPEG reconstruction

Use: `JpegReconstruct`, `ChromaUpsample` (src/request.rs).

A JPEG rebuilt from its quantised DCT coefficients (no model): `enhance[0]`, once, with `input: 'Jpeg'`. The tested setting is 40 iterations, `second_order` 0.5, `fidelity` 500; `iterations: 0` is the exact float decode.

```js
enhance: [{ JpegReconstruct: { iterations: 40, second_order: 0.5, fidelity: 500, chroma: 'Triangle' } }]
```

Traps:
- `chroma` (`'Triangle'` or `{ LumaGuided: { radius, epsilon } }`) is required exactly when the file is subsampled, `null` otherwise (`enhance[0].chroma`): read `probe`'s `jpeg.subsampling` first ([analysis](../analysis/index.md)).
- Refused: 12-bit, lossless, CMYK/YCCK, unusual sampling; it runs over the whole frame even with a region.
- Give FBCNN the plain decode, not a reconstruction (it was trained on ordinary decodes).

## The learned demosaic

Use: `DemosaicModel`, `DemosaicNoise` (src/raw/demosaic_model.rs); `MosaicNoise` (src/raw/mosaic_denoise.rs); `rawNoise` (bindings/node/lib.d.ts).

`pixl-demosaic-v1-bayer` / `-xtrans` demosaic and denoise a RAW in one, inside a `Scene` develop: `raw: { Scene: { …, demosaic: { Model: ref }, mosaic_denoise: null } }`. Their refs state `noise: { Map: { noise: 'MeasuredGreenFloor' } }`. Pick the file by `probe`'s `raw_cfa`; the develop's other fields: [raw](../raw/index.md).

```js
const dm = models.ref(info.raw_cfa === 'XTrans' ? 'pixl-demosaic-v1-xtrans' : 'pixl-demosaic-v1-bayer', host)
raw.Scene.demosaic = { Model: dm } // runs inside the graph's RawDevelop node
```

Traps:
- The other filter's model is refused by `raw.demosaic.cfa`. Don't add `mosaic_denoise` (PMRID) as well: the model already denoises.
- On CoreML with static shapes fix the file's `dimensions` to its 576 tile.
- `rawNoise` reads the same noise without developing; stating it back (`{ Map: { noise: { Stated: { k, sigma2 } } } }`) develops the same bytes. Keeping such numbers per camera is the host's ([raw](../raw/index.md)).
