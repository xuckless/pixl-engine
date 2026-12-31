# Runtime, providers and sessions

Up: [index](index.md). Related: [models](models.md), [enhance](enhance.md), [segment](segment.md), [prompt](prompt.md), [node](../node/index.md).
Full docs: docs/engine/enhance-ai.md ("Models", "Keeping a model loaded", "Measuring a device"), docs/integration.md section 7, docs/engine/surface.md ("A model's load"). Example tests: bindings/node/__test__/models.test.mjs, tests/ai_session.rs, tests/session_dimensions.rs, tests/coreml_cache.rs, tests/ai_benchmark.rs.

PIXL loads the ONNX Runtime you name once per process, registers exactly the provider you state, checks every graph against your description and keeps a loaded model only in a loaded model you own. Don't add onnxruntime-node, a session cache or a provider probe of your own: `benchmark` measures, you decide.

## The ModelRef

Use: `ModelRef`, `OnnxModel`, `ModelRan`, `CoreMlProvider` (bindings/node/types.d.ts); `SessionSpec`, `DimensionOverride` (src/ai/mod.rs); `ExecutionProvider` (src/request.rs); `bundledRuntime`, `runtimeLibraryPath` (bindings/node/lib.d.ts).

Every model in every request is a `ModelRef`: `{ Onnx: { model_path, runtime_library, provider, session } }`, or `{ Client: { id, version } }` for a model on the host's own runtime (Rust only: `ModelSession::client`, docs/engine/model-ports.md). `models.ref()` fills the first from your host values ([models](models.md#filling-a-ref)). Each `session` field is stated, none inherited:

```js
const rt = pixl.bundledRuntime()          // { library, version, providers: ['cpu', 'coreml'] } on macOS
const ref = { Onnx: {
  model_path: models.path('nafnet-sidd-w32'),
  runtime_library: rt.library,            // = pixl.runtimeLibraryPath()
  provider: 'Cpu',                        // or { CoreMl: {...} }, { DirectMl: { device: 0 } }, { Cuda: { device: 0 } }
  session: {
    threads: 4,                           // on Apple Silicon at most the P-core count
    optimisation: 'All',                  // 'Disable' | 'Basic' | 'Extended' | 'All'
    deterministic: true,
    intra_op_spinning: false,             // workers sleep between runs
    cpu_arena: false,                     // free each run's working memory (SAM 3's encoder: 3.6 GB, not 9 GB)
    dimensions: [],                       // or the file's dimensions fixed: [{ name: 'height', value: 512 }, …]
  },
} }
```

Traps:
- One runtime library per process: a request naming a different `runtime_library` than an earlier one is refused by name. A failed load of an accepted library refuses every later model call (`stage: "load-runtime"`): restart the process.
- `bundledRuntime()` throws `PixlError` `code: 'RuntimeNotBundled'` on a build without one (Linux dev builds): name your own library. The code is missing from `PixlError.code`'s union in lib.d.ts; compare the string.
- A session field left out is refused by `model` (for example `intra_op_spinning`), not defaulted.
- `intra_op_spinning`, `cpu_arena` and `threads` never change a sample; `dimensions` and the provider may (other kernels): keep the provider in a cache key.
- On Apple Silicon, `threads` past the performance cores is slower (`sysctl -n hw.perflevel0.physicalcpu`).

## Providers and CoreML

Use: `CoreMlProvider`, `CoreMlCache`, `CoreMlCacheUse` (bindings/node/types.d.ts); `ModelFile` (bindings/models/index.d.ts).

CoreML pays off only with static shapes: fix each name in the file's `dimensions` to a `Fixed` tile and tile at the same size. A host-owned `cache` makes the compile happen once.

```js
const host = { runtime_library: rt.library,
  provider: { CoreMl: { units: 'CpuAndGpu', format: 'MlProgram', static_shapes: true, low_precision_gpu: false,
    cache: { dir: '/abs/app-data/coreml', sha256: models.manifest().find((m) => m.id === 'nafnet-sidd-w32').files[0].sha256 } } },
  session: { threads: 4, optimisation: 'All', deterministic: true, intra_op_spinning: false, cpu_arena: false,
    dimensions: [{ name: 'height', value: 512 }, { name: 'width', value: 512 }] } }
const nafnet = models.ref('nafnet-sidd-w32', host)
nafnet.tiling = { Fixed: { width: 512, height: 512, overlap: 32 } }
```

Traps:
- `static_shapes: true` with a dimension still free is refused by `model.provider`, naming it, before CoreML compiles anything.
- `cache.dir` must exist, be absolute and writable; `cache.sha256` must be the model file's (the roster's pin): it is checked against the bytes at every load (about 1 s a GB). The engine makes `<dir>/<sha256>-<16 hex>`; you own and clear `dir`. `cache: null` compiles at every load.
- Never rewrite a model file while it loads: a change between the hash and the compile is refused by `….cache.sha256`, but one keeping length and mtime is not caught.
- the `model` call's report, `coreml_cache.existed`, says an earlier compile was there, not that CoreML used it; the load time tells.

## Keeping a model loaded

Use: `model`, `PixlObject` (bindings/node/lib.d.ts).

`model({ model: ref })` loads once and answers `objects.model`. Attach it as `models/<any name>` to a `convert`, `render`, `segmentPrompt` or `segmentConcept`; a request's model whose `ModelRef` equals it exactly runs on it (its report: `model_load_ms: 0`, `session_wait_ms`). One call runs on a loaded model at a time; others queue.

```js
const up = models.ref('realesr-general-x4v3', host)
const { model } = (await pixl.model({ model: up.model }, {}, { signal })).objects
try {
  await pixl.convert({ ...request, enhance: [{ Upscale: up }] }, { 'models/up': model })
} finally {
  model.close() // native memory V8 does not see
}
```

Traps:
- Load the `ModelRef` (`up.model`, `ref.decoder.model`), not the whole ref or bundle.
- Change one field of the ref (a `dimensions`, a provider) and load again.
- A cancelled load waits for ONNX Runtime's build (a CoreML compile can take minutes) before rejecting `Cancelled`, stage `load`. To stop a compile at once, load in a child process you can kill.
- Close them yourself; when and why: [objects you close](../node/objects.md).

## Measuring a device

Use: `benchmark` (bindings/node/lib.d.ts); `BenchmarkRequest`, `BenchmarkCase`, `BenchmarkFeed`, `Budgets` (src/ai/benchmark.rs).

`benchmark` measures each case (a model on a provider) and decides nothing: `registered`, `load_ms`, `first_run_ms`, `median_run_ms`, `peak_memory_delta_mb`, `repeatable`, `fits` and `over` against your budgets. Run it once per device (and after an OS or driver update); it takes no session.

```js
const { report } = await pixl.benchmark({
  cases: ['Cpu', { CoreMl: { units: 'All', format: 'MlProgram', static_shapes: false, low_precision_gpu: false, cache: null } }]
    .map((provider, i) => ({ name: `nafnet-${i}`, model: { Onnx: { ...nafnet.model.Onnx, provider } },
      feed: { Image: { input: nafnet.input, width: 512, height: 512, conditioning: [] } } })),
  repeats: 5,
  budgets: { max_load_ms: 30000, max_run_ms: 2000, max_memory_mb: 4096 },
})
for (const c of report.cases) console.log(c.name, c.registered, c.error ?? c.median_run_ms, c.fits)
```

Traps:
- A failing case is reported (`registered: false`, or `error`), not thrown; only an unmeasurable request rejects. Every case must name `cases[0]`'s runtime library.
- `feed` is `{ Image: { input, width, height, conditioning } }` (`Stated` conditioning only), `'Declared'` (every input at its declared shape; a free dimension makes the case unrunnable) or `{ Shapes: { inputs: [{ name, shape }] } }` for a non-image model (SAM's decoder).
- Memory figures depend on order (freed memory is reused): measure a model first in a fresh process for its whole footprint.
