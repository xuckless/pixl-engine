# Rendering on a GPU, for drags

Up: [index](index.md). Related: [ops](ops.md), [regions and inspection](regions-inspect.md), [graph](../node/graph.md), [objects](../node/objects.md).
Full docs: docs/engine/graph.md ("The GPU executor"), src/gpu/mod.rs. Examples: bindings/node/__test__/gpu.test.mjs; tests/gpu.rs.

The graph renders on a GPU by its `placement`: Metal on macOS, Vulkan on Windows and Linux. PIXL owns the kernels and the readback; you own the session. The CPU stays the reference: a kernel is held to a stated tolerance of it, not to the same bits.

## Session, graph, drag

Use: `gpu`, `render`, `applyEdits`, `cache`, `parity`, `hasGpu` (bindings/node/lib.d.ts), `GpuSpec`, `GpuFrameSpec` (bindings/node/types.d.ts).

1. `gpu({ spec: { backend, adapter } })` once per app.
2. Lower the photo's request to a graph once (`graphFromConvert`), and keep the graph and its files.
3. Each drag step: one `SetParam` on the node the slider belongs to, then a `render` with the same `cache`. What is above the edited node is not made again.
4. An export is `convert`, or a `render` with `placement: 'Cpu'`.

```js
const spec = { backend: process.platform === 'darwin' ? 'Metal' : 'Vulkan', adapter: 'HighPerformance' }
const { gpu } = (await pixl.gpu({ spec })).objects
const { cache } = (await pixl.cache({ budget_bytes: 1 << 30 })).objects
const lowered = await pixl.graphFromConvert({ request: { ...request, grade: null }, namespace: PHOTO_UID })
let { graph, ...files } = lowered.objects
// … add your Adjustment node after lowered.report.graded, with a UID you keep, and an output 'view' that reads it …
async function drag(value) {
  graph = (await pixl.applyEdits({ edits: [{ SetParam: { uid: TONE_UID, path: '/layer/stages/0/ops/0/Tone/highlights', value } }] }, { graph })).objects.graph
  return pixl.render({ ...RENDER, outputs: ['view'], placement: { PerNode: { cpu_nodes } } }, { graph, ...files, gpu, cache })
}
```

Traps:
- Nothing falls back. A kind with no kernel (decoders, models, a few serial algorithms: the list is in docs/engine/graph.md) is refused under `placement: 'Gpu'`, by its node. Name those nodes in `{ PerNode: { cpu_nodes } }`: the rest runs on the device.
- `placement` on a GPU without the object `gpu` is refused by `gpu`, and `gpu` beside `'Cpu'` by `placement`.
- An addon without the `gpu` feature refuses `gpu` with `NotImplemented`: check `hasGpu()` once.
- Every edit and render moves pixels between the devices where a CPU node meets a GPU one: `report.transfers` lists them. Group your CPU nodes at the start.
- `parity` renders both ways and says whether they agree within each op's tolerance: use it on a user's machine that looks wrong.
- Reading back the picture costs time too. A native host can draw an output into its own texture (`textures/<output>`); Node has no texture handle yet.
