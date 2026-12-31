# Objects you close

Up: [index](index.md). Related: [graph](graph.md), [ai](../ai/index.md), [gpu](../grade/gpu.md), [cancel](cancel.md).
Full docs: docs/engine/bindings.md, bindings/node/lib.d.ts (`PixlObject`). Example tests: bindings/node/__test__/models.test.mjs, gpu.test.mjs, held.test.mjs.

The engine keeps nothing between calls. What persists is a `PixlObject` you made, and you own its lifetime. Its memory is invisible to V8's collector, so waiting for garbage collection can hold hundreds of megabytes or device memory.

## Objects you close

Use: `PixlObject` (bindings/node/lib.d.ts); `graph`, `model`, `gpu`, `gpuFrame`, `cache`, `pool`, `font`, `still`, `embedding`, `cancelToken`.

| Object | Made by | Passed as | Close when |
| --- | --- | --- | --- |
| a graph | `graph`, `applyEdits`, every `graphFrom…` | `graph` | it is replaced, or the photo closes |
| a loaded model | `model({ model: ref })` | `models/<any>` | the model is no longer offered |
| an embedding | a `PromptEmbedding` node, `embedding({}, { bytes })` | `embedding` | the photo closes |
| a GPU session | `gpu({ spec })` | `gpu` | the app stops rendering on it |
| a GPU frame | `gpuFrame({ spec }, { gpu, samples })` | `gpu_frames/<key>` | its picture is replaced |
| a cache | `cache({ budget_bytes })` | `cache` | the photo closes |
| a thread pool | `pool({ workers })` | `pool` | the app ends |
| a still, pixels, a font, a sound | `still`, `pixels`, `font`, `sound`, the imports | `stills/<key>`, `pixels/<key>`, `fonts/<key>`, `audio_sources/<key>` | nothing in the graph names it |
| a kept output | `render` with the output in `keep` | `cachePin`'s `value`, a stroke's `backdrop` | it is unpinned |
| a stroke, an audio program | `strokeBegin`, `compileAudio` | `stroke`, `program` | it is finished |

Every one has `kind`, `closed` and `close()`. A call already using it keeps it until it ends; a later one is refused by its name.

```js
const { model } = (await pixl.model({ model: ref.model })).objects
try {
  for (const job of jobs) await pixl.convert(job, { 'models/enhance': model })
} finally {
  model.close()
}
```

Traps:
- None of them is JSON: a preset or a saved graph names keys, and you attach the objects.
- A model is matched by its `ModelRef` exactly. Change one field (a thread count, the provider) and the call loads the model again.
- One call runs on a loaded model at a time; others wait. A stroke or a program refuses a second call instead of queueing it: await each.
- A GPU frame keeps its device after the session is closed; close the frames too.
