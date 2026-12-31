# What convert did

Up: [index](index.md). Related: [pixels](pixels.md) (one rounding), [metadata](metadata.md), [errors](../node/errors.md), [colour](../colour/index.md), [measure](../analysis/measure.md).
Full docs: docs/integration.md, docs/engine/surface.md (The surface, Contracts, Measurements and analyses on the graph), docs/engine/graph.md (Render). Example tests: tests/conversions.rs, tests/sanity.rs, bindings/node/__test__/smoke.test.mjs.

`convert`'s report is `ConvertGraphReport { written, render }`:

- `written`: `Written::File { path, bytes }` for a `Sink::Path` (written whole through `atomic_write`) or `Written::Bytes(Vec<u8>)` for `Sink::Bytes`.
- `render`: `RenderReport { outputs, nodes, checks, transfers }`. Every node that ran has a `NodeReport`; every output is a named `Value`; every passed sanity check is a `CheckReport`; every CPU↔GPU move is a `Transfer`.

Don't re-probe the output to find out what happened when the graph already reports it, and never assume a path was lossless. The old `ConvertReport` with `report.color`, `report.loss`, `report.raw` and the stage report fields is not on the graph path; those stage facts are the nodes' `detail` lines, the outputs' `Value`s and the bytes.

## Reading ConvertGraphReport

Use: `ConvertGraphReport`, `Written` (src/graph/lower/convert.rs); `RenderReport`, `NodeReport` (src/graph/render.rs); `CheckReport` (src/request.rs).

| Field | Says |
| --- | --- |
| `written` | `File { path, bytes }` or `Bytes(Vec<u8>)`: the encoded output, exactly what landed |
| `render.outputs` | `(name, Value)` in the order asked: `file` (`Encoded`), `inspect` (plane/image), `measure` (`Measurement(ImageStats)`), `companion`, `beside` |
| `render.nodes` | one `NodeReport { uid, kind, at, micros, rect, cache_hit, exact, detail, device, parity }` per node instance in evaluation order; `detail` carries the node's line (e.g. `EncodeFile` states its encoder, dimensions, depth and byte count; `Framing`, `LensCorrection`, `Retouch`, `Enhance` and the master nodes state their own lines; `RawDevelop` currently leaves `detail` empty) |
| `render.checks` | one `CheckReport { stage, op, samples, check_us }` per sanity check that passed; `stage` names `nodes[<uid>]` (or `grade`), `check_us` is microseconds |
| `render.transfers` | CPU↔GPU moves: `Transfer { uid, direction, bytes }` |

```rust
let r = convert(request)?;
match &r.written {
    Written::Bytes(bytes) => { /* raw bytes, e.g. Encode::Pixels or Sink::Bytes */ }
    Written::File { path, bytes } => eprintln!("wrote {bytes} bytes to {path}"),
}
for n in &r.render.nodes {
    // n.kind, n.micros, n.rect, n.exact, n.detail, n.device, n.parity
}
let checks = &r.render.checks; // check_us is the one µs field; every other timing is in micros/ms
```

Traps:
- There is no "matches the source" flag: `convert` never re-probes its input. Comparing with the source's encoding is yours, with [suggestEncode](../analysis/index.md#suggestencode-match-the-sources-encoding).
- A failed check is never in `checks`: it rejects the call with `Invariant { stage: "nodes[<uid>]", detail }`, nothing written ([errors](../node/errors.md)).
- `NodeReport.detail` is a text line, not a structured serde object; where a typed report still exists (`ImageStats`, `MaskMeasureReport`, `RawNoiseReport`, `SegmentReport`, `PromptSegmentReport`, `Meta`) it is in the output `Value::Measurement` or the node's typed payload, not reconstructed from `detail`.
- `render.nodes` includes driver sub-renders and cache hits; `NodeReport.exact` is `false` for a node that measures what it sees (Dehaze/Denoise with no pinned measurement), and a cache hit reports `parity: Exact`.
- In Node the report is that JSON: `report.written`, `report.render`, the file itself in `objects.file`, and a measurement at `report.render.outputs.measure.report`.
