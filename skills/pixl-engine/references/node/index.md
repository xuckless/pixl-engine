# The Node binding

Up: [SKILL.md](../../SKILL.md). Related: [convert](../convert/index.md), [analysis](../analysis/index.md), [ai](../ai/index.md).
Full docs: bindings/node/README.md, docs/integration.md (sections 2, 3, 6), bindings/node/lib.d.ts. Example tests: bindings/node/__test__/smoke.test.mjs, version-check.test.mjs. The table of calls: docs/engine/bindings.md.

`@xuckless/pixl-engine` already turns `AbortSignal`s into the engine's cancel flag, engine errors into `PixlError`, request bytes into `Buffer`s and refuses a stale addon at load. Use the package's main export; don't wrap the raw addon yourself. This page covers what every call shares; the topic files cover the rest.

- [graph.md](graph.md): `graph`, `render`, `applyEdits`, and a photo's own graph (`graphFromConvert`): every measurement and model runs there.
- [cancel.md](cancel.md): `AbortSignal`, `cancelToken`, progress.
- [objects.md](objects.md): the native objects you `close()`.
- [errors.md](errors.md): `PixlError`, every `code`, what to change.

## Install and load

Use: `engineVersion`, `bindingVersion`, `buildInfo` (bindings/node/lib.d.ts), `BuildInfo` (bindings/node/types.d.ts).

The packages are on GitHub Packages under `@xuckless`, compiled binaries only, Node 20 or later. Shipped platforms: macOS arm64, macOS x64, Windows x64 (Linux is CI and development only). The engine, the binding, `@xuckless/pixl-models` and `@xuckless/pixl-agent` share one version.

```ini
# .npmrc
@xuckless:registry=https://npm.pkg.github.com
//npm.pkg.github.com/:_authToken=${GITHUB_TOKEN}
```

```js
const pixl = require('@xuckless/pixl-engine') // throws PixlError 'VersionMismatch' if the addon is another release
console.log(pixl.engineVersion(), pixl.buildInfo().commit)
```

Traps:
- Import the package (main `lib.js`), never `@xuckless/pixl-engine/index.js`: the raw addon takes positional `CancelToken`s, throws errors whose `message` is a JSON string, and skips the version check (bindings/node/lib.js header).
- `require()` throws `VersionMismatch` when the loaded `.node` is not this package's release. The usual cause is a stale local `pixl-engine.<platform>.node` beside `lib.js` or `NAPI_RS_NATIVE_LIBRARY_PATH`; delete it or reinstall. Never ship with `PIXL_ALLOW_VERSION_MISMATCH=1`.
- The registry token needs `read:packages`.
- Electron: load it in the main or a utility process, not a sandboxed renderer, and `asarUnpack` `node_modules/@xuckless/pixl-engine-*/**` (and `pixl-model-*`): a shared library cannot load from inside `app.asar` (docs/integration.md, section 3).
- Show the platform package's `THIRD-PARTY-NOTICES.txt` in the licence screen and ship its source archives unmodified (LibRaw CDDL, libheif and libde265 LGPL-3.0).

## One shape for every call

Use: `call`, `callSync`, `Reply`, `Given`, `Made`, `CallOptions` (bindings/node/lib.d.ts).

Every engine call is `pixl.name(request, objects, options)` and resolves `{ report, objects }`. `request` is JSON. `objects` holds what is not JSON, by name: files and samples as `Uint8Array`s, and the native objects earlier calls made. `options` is `{ signal }` and nothing else. What a call makes comes back in `objects` under the names the next call takes, so pass it on as it is.

```js
const { report: info } = await pixl.probe({ source: { Path: photo } })
const { report, objects } = await pixl.convert(request)          // sink 'Bytes'
fs.writeFileSync(out, objects.file)                              // a Buffer
const { report: rect } = pixl.callSync('framing_crop', { framing, width, height }) // on this thread, for the small ones
```

Traps:
- An object the call does not take, or of the wrong kind, is refused by its name (`gpu`, `embedding`, `models/x`). So is an unknown field of the request.
- A source is a path in the request or bytes in `objects.source` (`source: null` then where the table says it may be absent); both is refused.
- Calls of 0.22.0 that are gone as calls: `analyze`, `segment`, `faces`, `promptEmbedding`, `rawNoise`, `measureMask`, `regionReach`, `prepareRaster`, `suggestUpright`, `suggestLateralCa`, `suggestHealSource`. The analyses are nodes: [graph](graph.md#an-analysis-of-a-photo).

## The JSON shape

Use: `ConvertRequest`, `Source`, `Sink` (bindings/node/types.d.ts); the authoritative fields are `src/request.rs`. (`bindings/agent/manifest/engine.schema.json` is generated and older than the graph until the next build writes it.)

A request is the Rust type's serde form: snake_case fields, externally tagged enums. A unit variant is a string (`'None'`, `'Bytes'`, `'Cpu'`); a variant with data is a one-key object (`{ Path: '/a.jpg' }`, `{ Scale: { factor: 0.5 } }`, `{ TriangularNoise: { seed: 7 } }`); `Option` is `null`. Reports come back in the same shape.

```js
const shapes = {
  source: { Path: '/photos/a.jpg' },          // enum with data
  sink: 'Bytes',                              // unit variant
  resize: { Exact: { width: 1200, height: 800 } },
  pixel: { depth: null, channels: null },     // Option<...> = null keeps the source's
  dither: 'None',
}
```

Traps:
- `lib.d.ts`'s request types are loose (`Json & {...}`, `Encode = Json`); TypeScript will not catch a wrong field. Check names against `src/request.rs`.
- A missing required field or an unknown one rejects as `InvalidRequest` with `field: 'request'`; an optional field left out is `null`. The whole list: [the whole request](../convert/index.md#the-whole-request).
- There is no `Default` and no `Auto` anywhere. Don't invent `'Auto'`, `'Default'` or an empty object; state the value.
- Variant names are exact and case-sensitive: `'WebP'` not `'Webp'`, `'Lanczos3'`, `'NoFilter'` (PNG), `'Bt2020Ncl'`.

## Buffers and typed arrays

Use: `Given`, `Made` (bindings/node/lib.d.ts), `Source`, `RasterRef` (bindings/node/types.d.ts).

Bulk data crosses in `objects`, never as JSON: a `Bytes` sink's file as `objects.file`, a render's picture as `objects['outputs/<name>/rgb']` (a `Float32Array`), masks' PNGs as `Buffer`s, a sound's samples as a `Float32Array`. Where the report mentions an object, it holds the object's name.

```js
const { objects } = await pixl.convert({ ...request, sink: 'Bytes' })
fs.writeFileSync('/out/a.avif', objects.file)
await pixl.probe({ source: null }, { source: fs.readFileSync(photo) }) // a file in memory
```

Traps:
- Bytes inside a request (`RasterRef`'s `PngBytes`, an ICC profile) are JSON arrays of numbers: a 24 MP file becomes a hundred megabytes of text. Name a file instead (`{ Png: path }`).
- `Encode.Pixels` output is raw samples with no container; its colour is what the request asked for, see [encoders](../convert/encoders.md#pixels-raw-samples).

## Threads

Use: `ConvertRequest` (src/request.rs), `pool` (bindings/node/lib.d.ts).

Every call that does pixel work takes `threads` (1–1024): how many scoped threads that one call uses. A `render` takes `threads: { Scoped: n }`, or `'Pool'` for a `pool` you made (`pixl.pool({ workers })`) and attached: for many small renders, a drag above all. The engine keeps no pool and nothing between calls, and the output is bit-identical at any count. Encoders keep their own count inside `encode` (`Avif.threads` 1–64, `Jxl*.threads`). The Promise-returning calls run on libuv's pool, which has `UV_THREADPOOL_SIZE` slots (default 4): that is how many PIXL calls run at once.

```js
// Two concurrent exports on an 8-core budget: split it yourself.
process.env.UV_THREADPOOL_SIZE ??= '4' // must be set before the first async call
await Promise.all(jobs.map((r) => pixl.convert({ ...r, threads: 4 })))
```

Traps:
- Don't use `os.cpus().length` per call and then run calls in parallel: each call takes all of them. Batching and the split are the caller's.
- `threads: 0` is refused by field. Don't assume a default.
- AVIF's own `encode.threads` is the one exception to "same bytes at any count": 1 thread writes a different file from 2 or more (same quality). Use 2 or more for reproducible output.

## Features and build info

Use: `hasEnhance`, `hasGpu`, `buildInfo`, `bundledRuntime` (bindings/node/lib.d.ts), `BuildInfo` (bindings/node/types.d.ts).

`buildInfo()` names the loaded addon: `engine`, `binding`, `commit`, `dirty`, `kind` (`'release'` or `'development'`) and `features` (`'enhance'`, `'gpu'`, `'vendored'`). `hasEnhance()` says the model calls work; `hasGpu()` says this addon renders on a GPU (Metal on macOS, Vulkan on Windows).

```js
if (!pixl.hasEnhance()) disableAiFeatures() // model calls would reject 'NotImplemented'
const canDrag = pixl.hasGpu()               // otherwise render on 'Cpu'
```

Traps:
- Without a feature the call rejects `NotImplemented`; nothing falls back (no CPU fallback for a GPU request, no Lanczos for `Resampler: 'Ai'`). Check the flag and choose in the host.
- Whether a provider (CoreML, DirectML) works on this machine is `benchmark`'s question, not `buildInfo`'s; the runtime library path is `bundledRuntime()`: see [ai](../ai/index.md).
- Two addons stating one version are told apart by `buildInfo().commit`; log it with bug reports.
