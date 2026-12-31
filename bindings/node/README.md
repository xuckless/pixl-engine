# @xuckless/pixl-engine — the Node binding

Integrating it into a host app (install, Electron packaging, first requests,
models): see [docs/integration.md](../../docs/integration.md).

The PIXL engine for Node and Electron, published as compiled binaries to
GitHub Packages. You install a platform package that contains one `.node` file
and the shared libraries it needs. Licensed under the
[Mozilla Public License 2.0](../../LICENSE).

## Install

GitHub Packages asks for a token to install, even for a public package. Make a
personal access token with `read:packages`, then add to `.npmrc`:

```ini
@xuckless:registry=https://npm.pkg.github.com
//npm.pkg.github.com/:_authToken=${GITHUB_TOKEN}
```

```sh
npm i @xuckless/pixl-engine
```

The published release is 0.22.0, which has the earlier API. The rest of this
page describes the addon on `main`: build it from source (below).

```js
const pixl = require('@xuckless/pixl-engine')

const { report } = await pixl.probe({ source: { Path: 'IMG_0042.jpg' } })

const { objects } = await pixl.graph({ graph })            // the host's graph, as JSON
const drawn = await pixl.render({
  outputs: ['picture'], keep: [], at: { ticks: 0, timescale: 1 }, span: 'Instant',
  roi: null, scale: { num: 1, den: 1 }, placement: 'Cpu', threads: { Scoped: 8 },
  limits: { max_pixels: 200000000, max_side: 32768 },
}, { graph: objects.graph })
drawn.objects['outputs/picture/rgb']                       // a Float32Array, linear PixlRGB

const edited = await pixl.applyEdits(                      // one change, by the node's UID
  { edits: [{ SetParam: { uid, path: '/amount', value: 0.4 } }] },
  { graph: objects.graph },
)
```

Every call has one shape: `call(request, objects, options)` answers
`{ report, objects }`. The request and the report are the engine's own types
in their serde form; the objects are what is not JSON, by name. The calls, the
objects each takes and what they make are in
[docs/engine/bindings.md](../../docs/engine/bindings.md). `graph_from_psd` there
is `graphFromPsd` here; `call(name, …)` takes the engine's name, and
`callSync(name, …)` waits on this thread, for calls that compute a little
(`apply_edits`, `snap_point`).

- **Bytes** cross as `Uint8Array`s (a `Buffer` is one) and come back as
  `Buffer`s; a sound's samples are a `Float32Array` both ways. Both are copied
  on the way in.
- **Everything else** is a `PixlObject`: a graph, a still, a font, a loaded
  model, a GPU session, a cache, a thread pool, a stroke. Its native memory (a
  model can be hundreds of megabytes) is invisible to V8's collector, so
  `close()` one that is done with. A call already using it keeps it until it
  ends.
- **Errors** are `PixlError` instances with `code` (the variant), `message` and
  `detail` (the variant itself: `detail.InvalidRequest.field`).

`require()` refuses an addon that is not this package's release: the
compiled `.node` reports `engineVersion()` and `bindingVersion()`, and if
either differs from `package.json` loading throws `PixlError` with code
`VersionMismatch`, naming the versions and the likely cause (a stale
`pixl-engine.<platform>.node` beside `lib.js`, which the loader prefers to
the installed platform package). `PIXL_ALLOW_VERSION_MISMATCH=1` loads it
anyway.

**Cancelling.** `{ signal }`, an `AbortSignal`, cancels a call when it aborts:
the promise rejects with code `Cancelled` and nothing is written. The engine
looks between steps and inside a running model, never inside a codec, so a call
that finishes first resolves as usual. The promise settles only once the engine
has stopped. For progress, or for several calls at once, make the token
yourself and read it on a timer:

```js
const cancel = pixl.cancelToken()
const timer = setInterval(() => { bar.value = cancel.progress.done / cancel.progress.total }, 100)
try {
  await pixl.convert(request, { cancel })
} finally {
  clearInterval(timer)
}
```

**The GPU.** `hasGpu()` says whether this addon has it: Metal on macOS, Vulkan
on Windows and Linux. `gpu({ spec })` opens a session once; a render with
`placement: 'Gpu'` and that session attached as `gpu` runs on it. A node with no
kernel is refused, or listed in `PerNode`'s `cpu_nodes`; nothing falls back.

**Live strokes.** `strokeBegin`, then `strokeStamp` for each batch of dabs
(awaited before the next), then `strokeFinish`, whose `kind` is the node to put
in the graph.

**Sound.** `compileAudio` makes a `program`; `bounce` renders it to a sound,
`new AudioPlayer(program)` plays it block by block on this thread.

Each platform package carries an ONNX Runtime beside the addon (macOS arm64
1.28.2 and x64 1.23.2 with CoreML, Windows 1.24.4 with DirectML and
`DirectML.dll`), pinned in `ci/onnxruntime.json` and staged by
`scripts/bundle-onnxruntime.mjs`. `bundledRuntime()` says which (`library`,
`version`, `providers`) and `runtimeLibraryPath()` is the path to pass as
`runtime_library`; inside an Electron `app.asar` it points into
`app.asar.unpacked`, so unpack the platform package (`asarUnpack`). The
models are `@xuckless/pixl-models` (`bindings/models`). Concurrency is yours: the
pool has `UV_THREADPOOL_SIZE` slots (default 4).

## Building

```sh
npm install
npm run build          # napi build --platform --release → pixl-engine.<platform>.node, index.js, index.d.ts;
                       # postbuild makes index.js read its expected version from package.json
npm run build:ci       # the same without link-time optimisation (Cargo's `ci` profile), as CI builds it
npm test               # drives every call against ../../tests/images, the version guard, and the
                       # model calls on a real runtime (bundled beside the addon, or
                       # `sh ../../tests/models/fetch.sh --runtime`)
npm run check-versions # every version file agrees with package.json; index.js names none
```

On Linux, `ci/linux-dev.Containerfile` at the repository root is a complete
build environment:

```sh
podman build -t pixl-dev -f ci/linux-dev.Containerfile ci
podman run --rm -v "$PWD":/work:Z -v pixl-cargo:/usr/local/cargo/registry -w /work/bindings/node pixl-dev npm run build
```

## Requirements

The Windows and Intel Mac builds need a CPU with AVX2: Intel from 2013 (Haswell),
AMD from 2015. Apple Silicon needs nothing more.

## Shipping

`.github/workflows/release.yml` builds the addon for macOS arm64, macOS x64
and Windows x64 and stages beside each `.node`:
- the LGPL shared libraries (libheif, libde265; `scripts/bundle-shared-libs.mjs`)
  with their complete corresponding source and the LGPL-3.0 / GPL-3.0 texts
  (`scripts/bundle-lgpl-sources.mjs`);
- the shared library `pixl_libraw` (LibRaw under CDDL-1.0 with PIXL's MIT shim)
  with its sources, rebuild recipe and notice (`scripts/bundle-libraw-source.mjs`);
- the pinned ONNX Runtime (`scripts/bundle-onnxruntime.mjs`);
- `THIRD-PARTY-NOTICES.txt` (`scripts/bundle-notices.mjs`), for a host's licence screen.

It publishes `@xuckless/pixl-engine`, one `@xuckless/pixl-engine-<platform>`
package per target and the model packages to GitHub Packages.
