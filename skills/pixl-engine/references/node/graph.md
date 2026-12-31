# The graph: render, edits, analyses

Up: [index](index.md). Related: [objects](objects.md), [measure](../analysis/measure.md), [segment](../ai/segment.md), [gpu](../grade/gpu.md), [agent](../agent/index.md).
Full docs: docs/engine/graph.md, docs/engine/bindings.md, src/graph/mod.rs (`Graph`, `Node`, `Edit`). Example tests: bindings/node/__test__/smoke.test.mjs, models.test.mjs, held.test.mjs; bindings/agent/graph.js.

One typed graph is under every call. `convert` lowers a request to it and renders one output. Hold the graph yourself when you want more than one answer from a photo, a cache between renders, small edits, or a measurement.

## A graph and a render

Use: `graph`, `render`, `applyEdits`, `extent`, `graphJson` (bindings/node/lib.d.ts); `RenderRequest` (src/graph/render.rs).

A node is `{ uid, name, kind, curves, inputs }`. `uid` is 32 hex digits you make and never change; `kind` is `{ Kind: payload }`; `inputs` are `{ port, from }`. `outputs` name nodes.

```js
const uid = (n) => n.toString(16).padStart(32, '0')
const { graph } = (await pixl.graph({ graph: {
  nodes: [{ uid: uid(1), name: 'bg', curves: [], inputs: [], kind: { Solid: {
    rect: { x: 0, y: 0, width: 640, height: 360 }, rgb: [0.2, 0.2, 0.2], alpha: 1,
    colour: { headroom_nits: null, referred: 'Display', unbounded: false } } } }],
  outputs: [{ name: 'picture', from: uid(1) }],
} })).objects
const RENDER = { keep: [], at: { ticks: 0, timescale: 1 }, span: 'Instant', roi: null, scale: { num: 1, den: 1 },
  placement: 'Cpu', threads: { Scoped: 4 }, limits: null }
const { report, objects } = await pixl.render({ ...RENDER, outputs: ['picture'] }, { graph })
objects['outputs/picture/rgb'] // Float32Array, linear PixlRGB; report.outputs.picture has its size and colour
```

Traps:
- Samples are linear PixlRGB (1.0 = 203 cd/m²), not a display's. For a screen, render a file or codes through a sink node, or draw into a texture.
- `roi` is the full render, cut. The graph works out how far each op reads; you state no margin.
- A UID made from a counter that restarts, or at random on each load, breaks edits and caches: make it once and store it.

## Edits

Use: `applyEdits` (bindings/node/lib.d.ts), `Edit` (src/graph/edit.rs).

`applyEdits({ edits }, { graph })` answers a new graph and `report.undo`, the edits that take it back. An edit names its node by UID: `{ SetParam: { uid, path, value } }` (`path` is a JSON pointer into the payload), `SetCurve`, `AddNode`, `RemoveNode`, `TakeNode`, `Connect`, `Rename`, `MoveNode`, `SetOutput`, `ReplaceNode`.

```js
const next = pixl.callSync('apply_edits', { edits: [{ SetParam: { uid: uid(1), path: '/rgb', value: [0.3, 0.2, 0.2] } }] }, { graph })
undo.push(next.report.undo)
```

Traps:
- All of a list applies or none; the graph you gave is unchanged. Close it when you drop it.
- With a `cache` attached to `render` (`pixl.cache({ budget_bytes })`), only what an edit changed is rendered again.

## An analysis of a photo

Use: `graphFromConvert` (bindings/node/lib.d.ts), `ImageAnalysisKind` (src/graph/nodes/pipeline/image_analysis.rs).

`graphFromConvert({ request, namespace })` answers a `ConvertRequest`'s own graph, its files, and in the report `outputs`, `roi` and `graded`: the node whose picture the grade ends with. Add a node that reads it and render that output only: nothing is encoded.

```js
/** One node's report on the photo as `request` develops it. */
async function onPhoto(request, kind, given = {}, options = {}) {
  const lowered = await pixl.graphFromConvert({ request, namespace: PHOTO_UID }, given)
  const { graph: base, ...files } = lowered.objects
  const { graph } = (await pixl.applyEdits({ edits: [
    { AddNode: { index: 0, node: { uid: ASK_UID, name: 'ask', curves: [], kind, inputs: [{ port: 'image', from: lowered.report.graded }] } } },
    { SetOutput: { name: 'ask', from: ASK_UID } },
  ] }, { graph: base })).objects
  const { report, objects } = await pixl.render({ ...RENDER, outputs: ['ask'], roi: lowered.report.roi, limits: request.limits },
    { graph, ...files, ...given }, options)
  return { report: report.outputs.ask.report, objects } // PNGs under 'outputs/ask/…'
}
const faces = await onPhoto(request, { ImageAnalysis: { analysis: { Faces: faceRequest } } }, { 'models/faces': model })
```

| Kind | Reads | Page |
|---|---|---|
| `{ Measure }` | histograms, clipping, scopes | [measure](../analysis/measure.md) |
| `{ ImageAnalysis: { analysis: { Segment } } }`, `Faces` | masks, faces | [segment](../ai/segment.md) |
| … `{ PromptEmbedding: { encoder, guide } }` | the embedding, at `outputs/ask/embedding` | [prompt](../ai/prompt.md) |
| … `Upright`, `LateralCa`, `HealSource` | suggestions | [framing](../geometry/framing.md), [lens](../geometry/lens.md), [retouch](../geometry/retouch.md) |
| `{ MaskMeasure }` (port `mask`) | a mask's shape | [mask-measure](../analysis/mask-measure.md) |
| `{ RawNoise: { request } }` (no input) | a RAW's noise | [noise](../raw/noise.md) |

Traps:
- An analysis reads the picture after orientation, lens, retouch and grade. For the photo as it came, send `grade: null`, `retouch: null` and `region: null`.
- `ImageAnalysis` refuses an HDR picture by `inputs`, as the old calls refused an HDR file.
- Keep a `cache` across several analyses of a photo, or each decodes it again.
