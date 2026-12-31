# Integrating PIXL

Current host guide for the graph-era engine (2026-12-15). The full API and
contracts are in [docs/engine/surface.md](engine/surface.md), the graph and node
kinds in [docs/engine/graph.md](engine/graph.md), and the other topic docs are
indexed in [CLAUDE.md](../CLAUDE.md).

## Installing

**Rust.** The crate is not on crates.io. Use it from git, at a release's tag:

```toml
[dependencies]
pixl-engine = { git = "https://github.com/xuckless/pixl-engine", tag = "v0.23.0" }
```

[building.md](engine/building.md) lists the native prerequisites.

**Node.** `@xuckless/pixl-engine` is on GitHub Packages, which asks for a token
to install, even for a public package. See
[bindings/node/README.md](../bindings/node/README.md#install). The published
0.22.0 package has the pre-graph API.

The engine is licensed under the [Mozilla Public License 2.0](../LICENSE).

## What the engine is now

- **The graph is the engine (`src/graph/`).** `convert` is
  the request-shaped convenience: it probes the source, lowers a
  `ConvertRequest` to graph nodes, renders it at `request.threads` under
  `request.limits` and `request.cancel`, and writes the sink. It returns:

  ```rust
  pub struct ConvertGraphReport {
      pub written: Written,        // File { path, bytes } | Bytes(Vec<u8>)
      pub render: RenderReport,    // outputs, nodes, checks, transfers
  }
  ```

  There is no `ConvertReport` on this path: read `ConvertGraphReport::written`
  for what was written, `render.outputs` for the named outputs (`file`,
  `inspect`, `measure`, `companion`, `beside`), `render.nodes` for each
  `NodeReport` (`kind`, `rect`, `exact`, `detail`, `micros`, `device`,
  `parity`), `render.checks` for `CheckReport`s and `render.transfers` for
  CPU↔GPU moves. The old stage report fields (`report.color`, `report.loss`,
  `report.raw`, `report.retouch`, `report.held`, `ConvertReport::pixels` and
  the like) are gone.
- **The clean break is intentional (decision D4a).** The old `linear_resample`,
  `grade_device`, `held`, `mask_planes` and `hold_refines` request fields are
  gone; the graph always works in linear PixlRGB with straight alpha in its
  own plane and one rounding at the sink. A field the lowering does not carry
  is refused by name. `probe` still reads the container and its colour
  metadata without decoding pixels; `transcode` still holds the byte-exact
  DNG write and JPEG↔JXL repacks outside the graph.
- **Measurements and analyses are nodes.** `Measure`, `MaskMeasure`,
  `RawNoise`, `PromptSegment` and `ImageAnalysis` output `Value::Measurement`;
  `InspectPlane`/`GradeProbe` output planes. The former file-reading calls
  (`analyze`, `segment`, `faces`, `measure_mask`, `raw_noise`, `region_reach`,
  `prompt_embedding`, `segment_prompt`, `suggest_upright`,
  `suggest_lateral_ca`, `suggest_heal_source`) are gone from the Rust surface.
- **Documents, comps, timelines, effects, text and scenes are on the graph.**
  Their data models lower through `graph::lower` (`graph_from_document`,
  `graph_from_comp`, `graph_from_timeline`, importers for PSD/GIF/TIFF, PDF/AI,
  EPS preview, SVG, glTF). History, snapshots, project I/O, the render queue
  and the playback clock belong to the host (decision D2); `apply_edits` with an
  inverse and pure queries (`hit_test_bounds`, `snap_candidates`, …) replace
  the old session evaluators. Impure host state lives in the caller's
  `RenderCache`.
- **The CPU is the oracle and the GPU is the workhorse.** CPU output is
  bit-identical at any `threads` count. A graph render chooses `Placement`
  (`Cpu`, `Gpu(GpuTarget)`, `PerNode { gpu, cpu_nodes }`); GPU nodes are held
  to the stated per-op/per-graph parity classes, a node with no kernel is
  refused by `nodes[<uid>]`, and nothing falls back to the CPU. See
  [graph.md](engine/graph.md#the-gpu-executor-srcgpu-s6) for the 45 of 104
  kinds that have kernels (Vulkan verified on Linux; Metal not yet run; Windows runs on Vulkan, DX12 is dropped).

## Bindings

The bindings on `main` (`bindings/node`, `bindings/c`, `bindings/apple`,
`bindings/android`) and the agent tools (`bindings/agent`) are on the graph API;
[bindings.md](engine/bindings.md) says what has run. None of this is in a
published release: `@xuckless/pixl-engine`, `@xuckless/pixl-models` and
`@xuckless/pixl-agent` 0.22.0 have the earlier `convert` request and report.
Decision D4 keeps a released host on 0.22.0 until the next release.

## First calls

```rust
use pixl_engine::*;

let info = probe(Source::Path("IMG_0042.jpg".into()))?; // what the file is; never guess from the extension
let report = convert(ConvertRequest {
    source: Source::Path("IMG_0042.jpg".into()),
    sink: Sink::Path("IMG_0042.jxl".into()),
    input: info.input,                    // names the decoder; a wrong one is FormatMismatch
    resize: Resize::None,
    resampler: Resampler::Lanczos3,
    pixel: PixelSpec::keep(),
    encode: Encode::JxlLossless { effort: 7, threads: 4 },
    metadata: MetadataPolicy::preserve_all(),
    color: ColorPolicy::Preserve,
    raw: None,
    decode_reduce: None,
    upscaler: None,
    grade: None,
    dither: Dither::None,
    hdr: None,
    sdr: None,
    gain_map: None,
    threads: 4,
    limits: None,
    framing: None,
    region: None,
    inspect: None,
    overlays: None,
    enhance: None,
    lens: None,
    retouch: None,
    output_sharpen: None,
    measure: None,
    cancel: None,
    sessions: Vec::new(),
})?;
// report.written is Written::File { path, bytes } or Written::Bytes;
// report.render.nodes carries each node's line and timing.
```

The complete field list, units, refusals and examples are in
[surface.md](engine/surface.md#the-surface) and the topic docs
([colour](engine/colour.md), [grading](engine/grading.md),
[geometry](engine/geometry.md), [raw](engine/raw.md),
[formats](engine/formats.md), [enhance/models](engine/enhance-ai.md),
[graph](engine/graph.md)).

## Errors, cancelling, limits, threads

- **Errors name the field.** `PixlError::InvalidRequest { field, detail }` is
  the common case; `FormatMismatch`, `Decode`, `Encode`, `Unsupported`,
  `TooLarge`, `StaleCache`, `Cancelled` and `Invariant` are the rest
  ([errors.md](engine/errors.md)). `Invariant` names `nodes[<uid>]` (or the
  grade op path inside `grade`) and means a check rejected a non-number or an
  out-of-range alpha/coverage; nothing was written. Keep the caller's edit and
  show which field failed; never retry with the field dropped.
- **Cancelling** is the caller's `CancelToken` (`cancel` on requests and
  `RenderRequest`); checks are between steps and nodes, never inside a codec
  or a model's session build. `CancelToken::progress()` counts steps the
  engine has laid out: graph nodes, model windows and RAW bands.
- **Limits** (`Limits { max_pixels, max_side }`) are checked from headers
  before pixel buffers and at the first size known for derived pictures;
  `None` checks nothing.
- **Threads** (`1..=1024`) are always the caller's; `src/par.rs` runs scoped
  threads and ends them before the call returns. Output is bit-identical at any
  count on the CPU; model providers have their own determinism.
- **Writes** to `Sink::Path` go through `atomic_write` (temp beside target,
  flushed, renamed), so a failure or cancel leaves the previous file whole.

## Where to read next

- [engine/surface.md](engine/surface.md) — the Rust surface, requests,
  reports, checks, cancel, limits, threads.
- [engine/graph.md](engine/graph.md) — graph types, ops, planning, cache,
  edits, every node family, the GPU executor, scenes.
- [engine/pitfalls.md](engine/pitfalls.md) — the numbered invariants before
  editing the engine.
