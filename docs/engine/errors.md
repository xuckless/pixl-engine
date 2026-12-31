# Errors

Moved word for word out of CLAUDE.md on 2026-10-05 (the index is [CLAUDE.md](../../CLAUDE.md)). Item numbers ("item 33") refer to [pitfalls.md](pitfalls.md).

## Errors

`PixlError` is the whole story. Nothing is logged-and-swallowed, no path
half-succeeds, and no variant is a catch-all.

| Variant | Means |
|---|---|
| `Io { path, detail }` | the source could not be read or the sink could not be written |
| `InvalidRequest { field, detail }` | the request is self-contradictory — fix that field |
| `FormatMismatch { declared, detected }` | `input` does not match the bytes |
| `Decode { format, detail }` | the named decoder rejected the data |
| `Unsupported { operation, detail }` | a combination PIXL will not perform, e.g. resizing a mosaic |
| `EncoderUnavailable { encoder, detail }` | the codec is missing from the backing library build |
| `Encode { encoder, detail }` | the encoder ran and failed |
| `Metadata { kind, detail }` | metadata the caller asked for could not be read or attached |
| `Color { operation, detail }` | a colour transform could not be built or applied |
| `Model { stage, detail }` | the caller's model or runtime could not be loaded, did not have the shape its description states, or failed to run; `stage` says which (a mismatch fixable by a field is `InvalidRequest` naming it) |
| `Grade { stage, detail }` | a grade operation could not run on these pixels (a mask that does not fit the geometry); `stage` names the operation |
| `NotImplemented { feature }` | a named seam with no implementation in this build (a `ModelRef::Onnx` without the `enhance` feature) |
| `Cancelled { stage }` | the caller cancelled the request's `CancelToken`; nothing was written |
| `StaleCache { field, detail }` | a master cache no longer matches the request: `field` is what changed (`raw`, `enhance`, `lens`, `framing.orientation`, `pixel.channels`) or `engine` (another PIXL made it); make it again |
| `TooLarge { field, pixels, limit, side, max_side }` | a picture is past the request's `limits`, found from its header before its pixels were allocated; `field` names what brought it in (`source`, `gain_map`, `overlays[0].source.PngBytes`, `resize` …), `side` is its longer side |
| `Invariant { stage, detail }` | a check after a graph node (or a grade op inside a `GradeOps` node) found samples that are not numbers, an alpha/coverage outside `0..=1`, a buffer/rectangle different from the planned one, or a non-finite scalar/transform (Pass 98, [sanity-audit.md](sanity-audit.md)); `stage` is `nodes[<uid>]` (or `grade`), and `detail` names the first bad sample's pixel and channel, led by the grade field when an op made it (`grade.layers[0].stages[1].ops[2]: +∞ at pixel (924, 48) channel 0; 9 sample(s) not finite`). Nothing is written. A host keeps the user's edit and says which adjustment it was; it never retries with the op dropped |

Each check that passed is a `CheckReport` in the render's `checks`
(`ConvertGraphReport::render.checks` for `convert`); its `check_us` is in
**microseconds**, the one µs field in a report (a check at 24 MP takes a few
milliseconds, which `_ms` would round away).

House rules: no `todo!()`, no `unwrap()`/`expect()` outside `#[cfg(test)]`, no
`log::error!`-and-continue in a conversion path, and every `unsafe` block carries
a `// SAFETY:` note.
