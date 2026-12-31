# Cancelling and progress

Up: [index](index.md). Related: [objects](objects.md), [errors](errors.md), [ai](../ai/index.md) (model loads and runs).
Full docs: docs/engine/surface.md (Cancelling, Progress), bindings/node/lib.d.ts (`CallOptions`, `cancelToken`). Example tests: bindings/node/__test__/smoke.test.mjs ("an aborted signal…", "a caller's token…"), tests/cancel.rs.

PIXL already stops a call mid-flight (between stages, grade ops, model tiles, inside a running model and inside LibRaw's unpack) and counts its steps. The decision to cancel, and whether to show progress, are yours; nothing is pushed to you.

## Cancel with an AbortSignal

Use: `CallOptions` (bindings/node/lib.d.ts), as the third argument of every call.

Pass `{ signal }` as a call's last argument, after its objects. When it aborts, the call rejects with `PixlError` code `Cancelled` (`detail.Cancelled.stage` names where) at the engine's next check, and nothing is written. An already-aborted signal stops before a byte is read. The rejection comes only once the engine has stopped, so awaiting it means nothing of the call still runs.

```js
let current = new AbortController()
async function renderPreview(request) {
  current.abort() // the previous preview stops at its next check
  current = new AbortController()
  try {
    return await pixl.convert(request, {}, { signal: current.signal })
  } catch (e) {
    if (e.code === 'Cancelled') return null // superseded; no file was written
    throw e
  }
}
```

Traps:
- A codec is never interrupted: a long AVIF or JPEG XL encode finishes its current step (an AVIF grid is checked between tiles). A call that finishes before the next check resolves normally; handle both.
- Don't start the next heavy call on `abort()` and assume the CPU is free: await the old promise's rejection first if you schedule by load.
- CR3 and Fuji's compressed RAF decoders never read LibRaw's cancel flag and finish their unpack first.
- A model load cannot stop while ONNX Runtime builds the session (a CoreML compile can take minutes); the rejection waits for the build. To stop one at once, load in a process you can kill. Details: [ai](../ai/index.md).
- `docs/engine/bindings.md` lists which calls take a `cancel` object. For the others an aborted signal rejects at once if it was aborted first; `callSync` takes no signal.
- `options.signal` must be a real `AbortSignal`; anything else rejects with a `TypeError`, not a `PixlError`.

## Progress with a cancel token

Use: `cancelToken`, `PixlObject` (bindings/node/lib.d.ts).

Make a token with `pixl.cancelToken()`, pass it as the object `cancel`, and read `token.progress` (`{ done, total }`) on your own timer. The engine counts each window of a model's tiled run and each band of a RAW develop. `token.cancel()` stops the call as an aborted signal does.

```js
const cancel = pixl.cancelToken()
const timer = setInterval(() => {
  const { done, total } = cancel.progress
  if (total > 0) bar.value = done / total
}, 100)
try {
  return await pixl.convert(request, { cancel })
} finally {
  clearInterval(timer)
}
```

Traps:
- One token per call. A cancelled token stays cancelled, and a reused one keeps adding to its counters.
- `total` grows as the call reaches each stage that loops, so `done / total` can step back; a call with nothing counted reads `0 / 0`. Show indeterminate progress when `total` is 0.
- Reading progress or cancelling never changes a sample.
