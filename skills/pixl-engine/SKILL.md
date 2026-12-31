---
name: pixl-engine
description: Use when writing code that calls the PIXL image engine (@xuckless/pixl-engine, @xuckless/pixl-models, @xuckless/pixl-agent) from Node or Electron — converting, developing RAWs, grading, masking, HDR, lens and retouch, AI models (enhance, segmentation, upscaling) or the agent tools. PIXL makes no decisions; every field is stated and every refusal names the field to change.
---

# PIXL engine

PIXL is the image engine under Pixl Playroom and Space Pixl: it decodes, develops, grades and
re-encodes photographs, and reports what it did. This skill is for agents writing host code
(Node/TypeScript) against it. Look up what PIXL already does here before writing any image
code of your own.

These pages describe the engine after 0.22.0: one graph, one shape for every call. An app on the
published 0.22.0 uses the skill that shipped with it. `docs/engine/bindings.md` lists every call.

## The hard rule

**PIXL makes no decisions; you state every one, and you read what it did.**

- No defaults, no `Auto` variant. Pick the decoder (`input`, from `probe`), the size, the
  codec and every encoder knob, the colour policy, the threads. The engine never sniffs,
  guesses a quality, falls back to another codec or clamps to a device.
- A request PIXL will not perform is a `PixlError` whose `code` and detail name the field to
  change. Change that field; never retry with something else, never catch and continue.
- Read the report (what was written, every node that ran), never assume.
- It will not write a file whose colour description disagrees with its pixels.
- Batching, concurrency, progress, cancelling and "is this worth converting?" are yours.
  Objects you create (graphs, models, caches, GPU sessions, ...) are yours to `close()`.
- Don't hand-roll what is below: colour management, tone mapping, masks, resampling in linear
  light, white balance, lens maths, model tiling. It is all in the engine.

## Capability index

| You need to | Read | Names |
|---|---|---|
| Install, load, check the version and features | [node](references/node/index.md#install-and-load) · [features](references/node/index.md#features-and-build-info) | `engineVersion`, `buildInfo`, `hasEnhance`, `hasGpu` |
| Write a request in the binding's JSON shape | [the JSON shape](references/node/index.md#the-json-shape) | `ConvertRequest`, `Source`, `Sink` |
| Render more than one answer, edit in small steps, measure a photo | [the graph](references/node/graph.md) | `graph`, `render`, `applyEdits`, `graphFromConvert` |
| Pass or get pixels as Buffers and typed arrays | [buffers](references/node/index.md#buffers-and-typed-arrays) | `Source`, `RasterRef` |
| Cancel a call, read its progress | [cancel](references/node/cancel.md#cancel-with-an-abortsignal) · [progress](references/node/cancel.md#progress-with-a-cancel-token) | `cancelToken`, `CallOptions` |
| Handle an error by the field it names | [errors](references/node/errors.md#pixlerror) | `PixlError` |
| Close what you create | [objects](references/node/objects.md#objects-you-close) | `PixlObject` |
| Know what a file is before converting | [probe](references/analysis/index.md#probe-what-is-this-file) | `probe`, `SourceInfo` |
| Convert: every field of the request | [the whole request](references/convert/index.md#the-whole-request) | `convert`, `ConvertRequest` |
| Choose an encoder and its parameters | [encoders](references/convert/encoders.md) | `Encode` |
| Copy a JPEG into JPEG XL bit-exact (and back) | [bit-exact paths](references/convert/encoders.md#bit-exact-paths) | `JxlJpegRepack`, `JpegFromJxl` |
| Resize, depth, channels, dither, one rounding | [pixels](references/convert/pixels.md) | `Resize`, `Resampler`, `PixelSpec`, `Dither` |
| Keep or drop EXIF, ICC, XMP, IPTC | [metadata](references/convert/metadata.md#choosing-the-blocks) | `MetadataPolicy` |
| Read what happened | [the report](references/convert/what-happened.md#reading-convertgraphreport) | `ConvertGraphReport`, `RenderReport`, `NodeReport`, `CheckReport` |
| Match a file's encoding; eyedropper white | [suggestEncode](references/analysis/index.md#suggestencode-match-the-sources-encoding) · [eyedropper](references/analysis/index.md#whitebalancefrompixel-the-eyedropper) | `suggestEncode`, `whiteBalanceFromPixel` |
| Histograms, clipping, noise, scopes | [measure](references/analysis/measure.md) | `Measure`, `ScopeSpec` |
| Measure a mask (IoU, coverage) | [MaskMeasure](references/analysis/mask-measure.md#the-maskmeasure-node) | `MaskMeasure` |
| Pick a colour policy (keep, retag, convert) | [pick the policy](references/colour/index.md#pick-the-policy) · [policies](references/colour/policies.md) | `ColorPolicy`, `ColorSpaceRef` |
| HDR: tone map, expand, SDR rendition | [hdr](references/colour/hdr.md) | `ToneMapOperator`, `HdrWorking`, `SdrRendition` |
| One master out as SDR, PQ or gain map | [master](references/colour/master.md#one-master-out-by-the-sink) · [master cache](references/colour/master-cache.md) | `Master`, `Ceiling` |
| Read or write gain maps | [gain maps](references/colour/gain-maps.md) | `GainMapMode`, `GainMapEncode` |
| Decide when `raw` is needed and which mode | [raw](references/raw/index.md#raw-is-required-exactly-when-the-raw-is-developed) | `RawMode` |
| Develop a RAW (Scene, Develop, preview) | [develop](references/raw/develop.md) | `RawMode`, `Highlights`, `SceneDemosaic` |
| Camera colour and DCP profiles | [camera colour](references/raw/camera-colour.md) | `CameraColour`, `readCameraProfile` |
| A RAW's noise, the mosaic denoiser | [noise](references/raw/noise.md) | `MosaicNoise`, `RawNoise` |
| Read DNG opcodes, write DNG or linear DNG | [dng](references/raw/dng.md) | `dngLensCorrection`, `DngCompression` |
| Grade: layers, stages, ops, presets | [grade](references/grade/index.md#a-grade-is-layers-of-stages-of-ops) · [ops](references/grade/ops.md#the-op-set) | `Grade`, `GradeOp`, `GradeSpace` |
| Masks: shapes, algebra, refine | [masks](references/grade/masks.md) | `Mask`, `MaskComponent` |
| A 1:1 tile, a mask or key plane | [regions and inspect](references/grade/regions-inspect.md) | `Region`, `Inspect`, `cachePin` |
| Watermark, output sharpening | [output](references/grade/output.md) | `Overlay`, `OutputSharpen` |
| Grade slider drags on the GPU | [gpu](references/grade/gpu.md#session-graph-drag) | `gpu`, `GpuSpec`, `parity` |
| Orient, straighten, crop, upright | [framing](references/geometry/framing.md) | `Framing`, `uprightFromLines`, `framingCrop` |
| Lens distortion, CA, vignetting | [lens](references/geometry/lens.md) | `LensCorrection`, `lensFrame` |
| Clone, heal, fill, AI remove, red eye | [retouch](references/geometry/retouch.md) | `Retouch`, `HealSourceReport` |
| Install models and fill a `ModelRef` | [models](references/ai/models.md) · [sessions](references/ai/sessions.md) | `manifest`, `ref`, `model` |
| Enhance, demosaic, denoise, upscale | [enhance](references/ai/enhance.md) | `EnhanceStep`, `DemosaicModel`, `UpscalerRef` |
| Subject, sky, people, faces | [segment](references/ai/segment.md) | `SegmentFrame`, `FacesFrame` |
| Select by box, clicks or a phrase | [prompt](references/ai/prompt.md) | `ImageAnalysisKind`, `segmentPrompt`, `segmentConcept` |
| What a device can run | [benchmark](references/ai/sessions.md#measuring-a-device) | `benchmark` |
| Give an LLM agent editing tools | [agent](references/agent/index.md) · [tools](references/agent/tools.md) · [wiring](references/agent/wiring.md) | `toolList`, `run`, `engineAdapter`, `renderPhoto` |
| Auto masks and "select the sky" without an LLM | [human path](references/agent/human-path.md) | `auto`, `select`, `route` |

## The minimal call

```js
const pixl = require('@xuckless/pixl-engine')

const { report: info } = await pixl.probe({ source: { Path: 'IMG_0042.jpg' } }) // what the file is: never guess from the extension
const { report } = await pixl.convert({
  source: { Path: 'IMG_0042.jpg' },
  sink: { Path: 'IMG_0042.jxl' },
  input: info.input,                                   // names the decoder; a wrong one is FormatMismatch
  resize: 'None',
  resampler: 'Lanczos3',
  pixel: { depth: null, channels: null },              // null: the source's
  encode: { JxlJpegRepack: { effort: 7, threads: 4 } },// bit-exact, about 19% smaller
  metadata: { exif: true, icc: true, xmp: true, iptc: true },
  color: 'Preserve',
  dither: 'None',
  threads: 4,                                          // yours; the bytes are the same at any count
  // every other field is null when unused: references/convert/index.md
}, {}, { signal: AbortSignal.timeout(30_000) })

console.log(report.written)
```

On failure, `err.name === 'PixlError'` and `err.code` names the variant ([errors](references/node/errors.md#pixlerror)).

## Where to go next

- Every field of `convert`, once: [the whole request](references/convert/index.md#the-whole-request).
- A photo editor's render loop (edits, regions, caches, GPU drags): [the graph](references/node/graph.md), [grade](references/grade/index.md), [regions](references/grade/regions-inspect.md), [gpu](references/grade/gpu.md).
- A RAW pipeline: [raw](references/raw/index.md), then [colour](references/colour/index.md).
- Anything with a model: [ai](references/ai/index.md) first; it says which package and session each needs.
- An agent that edits photos: [agent](references/agent/index.md).
- Names and where they are defined: [apis.txt](apis.txt). Full engine docs (in the repo): `docs/integration.md`, `docs/engine/`.
