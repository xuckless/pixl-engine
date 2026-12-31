# Errors

Up: [index](index.md). Related: [cancel](cancel.md), [convert](../convert/index.md), [grade](../grade/index.md) (an op's field path).
Full docs: docs/engine/errors.md, docs/integration.md (section 6), src/error.rs, bindings/node/lib.d.ts (`PixlError`). Example tests: bindings/node/__test__/smoke.test.mjs (every "refuses by field" test).

PIXL never guesses and never falls back: a request it will not perform is refused with the field to change. Don't pre-validate requests with your own rules or retry with a second-best setting; read the error and fix the field.

## PixlError

Use: `PixlError` (bindings/node/lib.d.ts, `code`, `message`, `detail`); the variants are `PixlError` in src/error.rs.

Every rejection from an engine call is a `PixlError` with `code` (the variant), `message` (English, for logs) and `detail` (the variant in serde form: `detail[code]` holds its fields). `InvalidRequest` names the field in `detail.InvalidRequest.field`, as a path into your request (`encode.speed`, `measure.scopes.waveform.columns`, `grade.layers[0].stages[1].ops[2]`), or into your graph (`nodes[<uid>].rgb`).

```js
try {
  return await pixl.convert(request, {}, { signal })
} catch (e) {
  if (!(e instanceof pixl.PixlError)) throw e // TypeError: a wrong options object
  switch (e.code) {
    case 'InvalidRequest': return fixField(e.detail.InvalidRequest.field, e.message)
    case 'Unsupported':    return notSupported(e.detail.Unsupported.operation, e.message)
    case 'TooLarge':       return tooBig(e.detail.TooLarge) // { field, pixels, limit, side, max_side }
    case 'Cancelled':      return null
    default: throw e
  }
}
```

| `code` | Means | What to change |
| --- | --- | --- |
| `InvalidRequest` | the request contradicts itself or a field is out of range (also a JSON shape serde cannot read: field `request`) | `detail.InvalidRequest.field` |
| `Unsupported` | a combination PIXL will not perform (a buffer an encoder cannot take, `suggestEncode` with no recorded quality) | `detail.Unsupported.operation`; the message names the field |
| `FormatMismatch` | `input` disagrees with the bytes (`declared`, `detected`) | take `input` from `probe` |
| `Io` | the source could not be read or the sink written (`path`) | the path, permissions |
| `Decode` | the named decoder rejected the file (`format`) | the file; report it as unreadable |
| `EncoderUnavailable` | the codec or a parameter is missing from this build (`encoder`) | a field the build supports (`encode.tune: 'Iq'` needs aom 3.12) |
| `Encode` | the encoder ran and failed | the encode parameters |
| `Metadata` | a metadata block asked for could not be read or attached (`kind`) | `metadata` |
| `Color` | a colour transform could not be built or applied | `color`, the profile: [colour](../colour/index.md) |
| `Model` | a model or runtime failed to load or run (`stage`) | the `ModelRef`: [ai](../ai/index.md) |
| `Grade` | a grade op could not run on these pixels (`stage`) | the op: [grade](../grade/index.md) |
| `NotImplemented` | not in this build (`feature`) | check `hasEnhance()` / `hasGpu()`: [features](index.md#features-and-build-info) |
| `Cancelled` | the signal aborted (`stage`); nothing written | nothing: [cancel](cancel.md) |
| `TooLarge` | a picture past `limits`, found from its header (`field`, `pixels`, `limit`, `side`, `max_side`) | refuse the file, or raise `limits`: [limits](../convert/index.md#limits) |
| `StaleCache` | a master cache no longer matches the request (`field`) | make the cache again: [colour](../colour/index.md) |
| `Invariant` | a check between stages found NaN, an infinity or an alpha outside 0–1 (`stage`, `detail`); nothing written | the op the `detail` names (below) |
| `VersionMismatch` | thrown by `require()` | reinstall: [install](index.md#install-and-load) |
| `RuntimeNotBundled` | `bundledRuntime()` on a build with no ONNX Runtime | name `runtime_library` yourself |
| `Serialize` | a report could not be serialised (a binding fault) | report it |

Traps:
- Match on `code` and `detail`, never on `message` text: the wording changes between releases.
- Don't retry a refused request with a field dropped or changed by guess (another encoder, no gain map, `Preserve` instead of a conversion). That is the fallback PIXL refuses to do; ask the user or fix the code.
- `Invariant`: keep the user's edit and say which adjustment made it. `detail.Invariant.detail` leads with the grade field (`grade.layers[1].stages[0].ops[3]: +∞ at pixel (924, 48) channel 0; …`, or `sdr.grade.…`); map that path back to the op in your document. Never re-render without the op.
- An option other than `signal`, or a value that is no object the binding knows, is a `TypeError` from `lib.js`, before the engine sees the request.
- `RuntimeNotBundled` and `Serialize` come from the binding, not `src/error.rs`; `lib.d.ts`'s `code` union omits `RuntimeNotBundled`, so a `switch` on it needs a `default`.
- In a build without `enhance` a malformed model request is still refused by its field first; `NotImplemented` comes only for a request that would otherwise run. Check `hasEnhance()` before offering the feature rather than probing with a call.
