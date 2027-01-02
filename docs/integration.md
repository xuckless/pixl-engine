# Integrating PIXL

A host's guide. The full API and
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

Cargo does not read a dependency's build settings, so put PIXL's into your own
`.cargo/config.toml`, as in [the engine's](../.cargo/config.toml):

```toml
[target.'cfg(target_arch = "x86_64")']
rustflags = ["-C", "target-cpu=x86-64-v3"]   # AVX2: Intel from 2013, AMD from 2015

[env]
# One rounding a step in Little CMS, as on every other platform.
CFLAGS_aarch64_apple_darwin = "-ffp-contract=off"
CFLAGS_aarch64_apple_ios = "-ffp-contract=off"
CFLAGS_aarch64_apple_ios_sim = "-ffp-contract=off"
CFLAGS_aarch64_linux_android = "-ffp-contract=off"
```

Without the first, an x86-64 build makes the same bits, a few per cent slower on
the CPU. The released C libraries are built with both.

**C.** Each [release](https://github.com/xuckless/pixl-engine/releases) has the
library for Linux, Windows, Mac, iPhone and iPad, and Android, with its header
[pixl.h](../bindings/c/include/pixl.h) ([shipping.md](engine/shipping.md)). Every
other language goes through it; a Node wrapper comes later.

**HEIC and AVIF are yours to decode** with the system's own decoder: pass PIXL the
pixels. iPhone and iPad builds read them through Apple's.

The engine is licensed under the [Mozilla Public License 2.0](../LICENSE).

## What the engine is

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

  Read `ConvertGraphReport::written`
  for what was written, `render.outputs` for the named outputs (`file`,
  `inspect`, `measure`, `companion`, `beside`), `render.nodes` for each
  `NodeReport` (`kind`, `rect`, `exact`, `detail`, `micros`, `device`,
  `parity`), `render.checks` for `CheckReport`s and `render.transfers` for
  CPU↔GPU moves.
- **The graph always works in linear PixlRGB with straight alpha in its
  own plane and one rounding at the sink. A field the lowering does not carry
  is refused by name. `probe` still reads the container and its colour
  metadata without decoding pixels; `transcode` still holds the byte-exact
  DNG write and JPEG↔JXL repacks outside the graph.
- **Measurements and analyses are nodes.** `Measure`, `MaskMeasure`,
  `RawNoise`, `PromptSegment` and `ImageAnalysis` output `Value::Measurement`;
  `InspectPlane`/`GradeProbe` output planes.
- **Documents, comps, timelines, effects, text and scenes are on the graph.**
  Their data models lower through `graph::lower` (`graph_from_document`,
  `graph_from_comp`, `graph_from_timeline`, importers for PSD/GIF/TIFF, PDF/AI,
  EPS preview, SVG, glTF). History, snapshots, project I/O, the render queue
  and the playback clock belong to the host (decision D2); `apply_edits` with an
  inverse and pure queries (`hit_test_bounds`, `snap_candidates`, …) are
  the engine's part. Impure host state lives in the caller's
  `RenderCache`.
- **The CPU is the oracle and the GPU is the workhorse.** CPU output is
  bit-identical at any `threads` count. A graph render chooses `Placement`
  (`Cpu`, `Gpu(GpuTarget)`, `PerNode { gpu, cpu_nodes }`); GPU nodes are held
  to the stated per-op/per-graph parity classes, a node with no kernel is
  refused by `nodes[<uid>]`, and nothing falls back to the CPU. See
  [graph.md](engine/graph.md#the-gpu-executor-srcgpu-s6) for the
  kinds that have kernels (verified on Vulkan and Metal; Windows is to run on Vulkan).

## Bindings

PIXL supplies Rust and C ([bindings.md](engine/bindings.md)). A Node wrapper
over the C interface comes later.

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
    colour: ColourPolicy::Preserve,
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

## More frames, and the first answer sooner

- **Two frames in flight.** A `GpuSession` and a `RenderCache` are shared by
  threads, so a host can render frame N + 1 on a second thread while the device
  works on frame N and the screen shows frame N − 1. The processor and the device
  then work at once: on an RTX 5060 scenes of 100 to 1,000 sprites come 1.5 to 1.9
  times as often, each 5 to 25 % later than alone (99 in 100: up to 80 % later).
  A third frame gains little and answers later still. Use it for
  playback and for scenes near their budget; while a hand draws, one frame at a
  time answers soonest. The samples are those of a frame made alone.
- **One graph, not copied.** Keep one `Arc<Graph>`, edit it with
  `edit_graph(Arc::make_mut(&mut graph), &edits)`, and hand each render a clone of
  the `Arc`.
- **What the hand is at, first.** `roi` renders a rectangle exactly as the full
  render has it: ask for the part under the pointer, then the rest, and cancel the
  rest by its `CancelToken` when the next input comes. Ask for a few large parts:
  each render has its own fixed cost. On a picture with Dehaze or Denoise, which
  measure the whole, give every render the same `RenderCache`: the first measures
  over the whole input (a whole render does too), and each part after it reads only
  its own neighbourhood, until something under the measuring op changes (an op
  before it, its radius or reach, the picture), which measures again, once.
  Where the whole frame is too slow even so,
  render at a smaller `scale` while the hand moves, and at 1/1 when it stops.
- **Ahead of time.** A render fills the caller's `RenderCache`, so while nothing
  moves, render the next frame of a timeline or the next screen of a page into it
  on a spare thread and drop the result; asked for again, it comes from there while
  the cache has room.
- **Many small things in one node.** `Sprites` and `Boxes` draw thousands of
  pictures and of rounded boxes as one node each; thousands of nodes cost the
  processor more than they cost the device.

## Keeping the GPU's compiled kernels

A first launch on a driver with no shader cache of its own compiles for a while.
On Vulkan, keep what was compiled: after `GpuSession::prepare` has finished (or
on the way out), write `session.compiled()` to a file in your application's own
cache folder, through a temporary file and a rename, and at the next launch open
with `unsafe GpuSession::open_compiled(spec, &bytes)`. The folder must be one
nothing untrusted can write: the driver runs what is in the file. A refusal by
`compiled` means the file was damaged; delete it and use `open`. After a driver
or engine update `compiled_used()` is false: save again.

## Drawing into the host's own texture (Rust)

On a session made on the host's `wgpu` device, render with the output named in
`device_outputs` and give the picture to `GpuTexture::write_at(image, origin,
signal)`, `origin` being the canvas pixel the texture's texel (0, 0) shows
(`[0, 0]` unless the view is scrolled). The write is submitted and not waited
for: the host's next submit on the same queue sees it. A session keeps at most
two texture copies unfinished, so a host that writes faster than the card draws
is held back rather than queueing frames. The render itself still waits for the
checks of its outputs. A native texture (Metal, DMA-BUF, D3D11) is finished
when the call returns.

A window that stays up is a `GpuView` (`examples/window.rs`): make one of the
texture's spec and signal, and each frame call `show(request, texture)` with
the window as `request.roi` and one `RenderCache` from frame to frame. It
renders only what a scroll or an edit changed, keeps the picture in the
window's own pixels, and gives the texture the same bits as a whole render.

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
  or a model's session build. A long GPU render reaches the device in parts of a
  few milliseconds, no more than two waiting on it, and the token is read between
  them: a dropped frame gives the device back within about one part, never
  splitting a pass (so a single very large pass is waited out).
  `CancelToken::progress()` counts steps the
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
