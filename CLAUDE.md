# CLAUDE.md — PIXL engine

The index for anyone, human or AI, working on this crate. The roadmap is
[TODO.md](TODO.md); how to contribute is [CONTRIBUTING.md](CONTRIBUTING.md).

## What PIXL is

A media engine (photo, video, sound, vector, type, design, 3D, effects) that
**makes no decisions**. The caller states everything
(format, geometry, kernel or model, codec, every encoder parameter, colour
target, threads, metadata). PIXL does exactly that and reports what it did, or
returns an error naming the field to change. It will not write a file whose
colour description disagrees with its pixels.

It does not sniff formats, probe the device, pick a model, own a thread pool,
batch, call back, or fall back to a second-best path. Batching, concurrency,
progress, storage and every "is this worth it?" judgement are the caller's.

## What holds everywhere

One typed graph runs everything: `convert`, documents, comps, timelines, scenes.

- Every edge carries linear PixlRGB; a node may compute inside in a stated space.
- Every node has a permanent UID the caller makes, and declares the area and the
  frames it needs. Every parameter is a curve over time. An edit is a small change
  to a property, addressed by UID.
- **The CPU is the oracle**: bit-exact, the same at any thread count. **The GPU does
  most of the visual work**, held to a stated tolerance per op, through `wgpu` on
  Metal and Vulkan (Windows too: no DX12). Kernels stay WebGPU-conformant WGSL.
- **Platforms:** Mac, Windows, Linux, iPhone, iPad and Android, all first-class; the
  web is next, first-class too.
- PIXL supplies Rust and C ([shipping.md](docs/engine/shipping.md)). One crate. No
  model is built in: a client brings its own ([model-ports.md](docs/engine/model-ports.md)).
  libheif is off by default: the host decodes HEIC and AVIF.
- FLAC is the audio format, JXL the picture format; video formats, project formats and
  containers are the host's. Real-time audio shares the graph's authoring model and runs
  on its own CPU runtime (`audio/`).
- SIMD by hand is added only where a CPU path is measured to miss a frame rate or an audio
  deadline. Solve the general case; a special case needs a stated reason.
- Every node kind is held to its numbers by a test that fails when its output is 3 % wrong.

## Contracts

- **Threads are the caller's** (`1..=1024`, scoped, no pool; `src/par.rs`).
  CPU output is bit-identical at any thread count.
- **Formulas follow their proofs** (`proofs/pixlrgb/`, Lean 4): a proved
  formula changes only with its proof, and a new colour formula is proved.
- **One rounding**, straight to the output depth; into `F32` nothing rounds
  (item 12). Nothing quantises inside a render.
- **A region is the full render, cut** (items 18, 19). A spatial op sums
  exactly and states its reach, or says it measures what it sees.
- **Identities are bit-exact** (item 15): an op at its identity touches no
  sample.
- **Refuse by field, never guess.** No `Default`, no `Auto`, no fallback.
- **Every written sample is a number.** `src/sanity.rs` checks the float pass
  after every stage and op; a NaN or infinity is `Invariant`, nothing written.
- **Limits before allocation** (`src/limits.rs`); **cancel between steps**
  (`src/cancel.rs`), never changing a sample.
- **The engine keeps nothing** the caller did not create.
- **House rules:** no `todo!()`; no `unwrap()`/`expect()` outside
  `#[cfg(test)]`; no log-and-continue; every `unsafe` has a `// SAFETY:`
  note; no catch-all error variant; a caller's file goes through
  `atomic_write`; every parser of untrusted bytes has a fuzz target.

## Rules for changes

- **The coding style is caveman code**:
  [xuckless/caveman-code](https://github.com/xuckless/caveman-code).
- **No implicit or undefined state**: a mode is one enum, data sits on the
  variant that owns it, no sentinel values, no `_ =>` arm over an enum this
  crate owns.
- A test's expected value comes from a formula, a specification or a reference
  file, never from PIXL's own output.
- A replaced path is deleted, not deprecated.
- Keep the topic doc current when its code changes: settled work as its
  contract, removed things in a line. Docs follow the code in the same commit.
- In a container, cap memory (`--memory=10g --memory-swap=10g`): an uncapped
  build or test run can freeze the machine.

## Building and testing ([building.md](docs/engine/building.md))

```sh
cargo build                                             # the engine
cargo test --profile ci --lib                           # the unit tests, as CI runs them
cargo test --profile ci --features libheif              # every suite
#   --features enhance              + the model suites (sh tests/models/fetch.sh once)
#   --features schema --test schema             engine.schema.json is the types
cargo check --profile ci --all-targets --features enhance   # between changes
cargo clippy --all-targets --features enhance
cargo run --profile ci --example schema --features schema -- bindings/c/engine.schema.json
cargo run --release --example pixl -- probe tests/images/jpeg_test.jpeg
ci/package.sh linux-x64                                 # the C library as it ships
```

- A Linux build environment is `ci/linux-dev.Containerfile`.
- Fixtures: `sh tests/raws/fetch.sh`, `sh tests/colour/fetch.sh`. A missing
  fixture fails the test, it never skips.
- Tests write into a temp directory; `tests/images/` holds sources only.
- CI is minimal (D43): one Linux check on a pull request, the wiki, and
  `binaries.yml` by hand for a release. Never add to it without the owner.

## Map

| Area | Doc | Source |
|---|---|---|
| The graph: values, curves, ops, plan, cache, edits (S1+S2) | [graph.md](docs/engine/graph.md) | `src/graph/`, `time.rs` |
| Text: fonts, shaping, layout, outlines (S8) | [text.md](docs/engine/text.md) | `src/text/`, `src/graph/nodes/text/` |
| Import: SVG, PDF/AI, EPS preview, PSD/GIF/TIFF layers | [import.md](docs/engine/import.md) | `src/svg_import.rs`, `src/pdf/`, `src/graph/lower/pdf/` |
| Scenes: cameras, lights, meshes, the rasteriser, glTF (S9) | [scene.md](docs/engine/scene.md) | `src/graph/nodes/scene/`, `src/graph/lower/gltf.rs` |
| The API, reports, cancel, limits, threads | [surface.md](docs/engine/surface.md) | `src/lib.rs`, `request.rs`, `par.rs` |
| Formats, encoders, AVIF, metadata | [formats.md](docs/engine/formats.md) | `src/decode/`, `src/encode/` |
| Colour, HDR, PixlRGB | [colour.md](docs/engine/colour.md), [pixlrgb/](docs/pixlrgb/README.md) | `src/color/` |
| The master, the look, the master cache | [master.md](docs/engine/master.md) | `src/color/master.rs`, `master_cache.rs` |
| Grade ops, masks, overlays | [grading.md](docs/engine/grading.md) | `src/color/grade*.rs`, `mask*.rs` |
| Lens, upright, retouch, framing | [geometry.md](docs/engine/geometry.md) | `src/lens.rs`, `warp.rs`, `retouch/`, `framing.rs` |
| Gain maps | [gain-maps.md](docs/engine/gain-maps.md) | `src/gainmap/` |
| RAW, camera colour | [raw.md](docs/engine/raw.md) | `src/raw/`, `demosaic/`, `data/camera-colour/` |
| DNG | [dng.md](docs/engine/dng.md) | `src/dng/` |
| A client's models: the three ports | [model-ports.md](docs/engine/model-ports.md) | `src/ai/port.rs`, `src/maker.rs`, `src/graph/mod.rs` |
| Models, enhance, segment | [enhance-ai.md](docs/engine/enhance-ai.md), [roster](docs/ai/roster.md), [runtime](docs/ai/runtime.md), [SAM 3](docs/ai/sam3.md) | `src/enhance/`, `src/ai/` |
| GPU | [graph.md](docs/engine/graph.md) "The GPU executor" | `src/gpu/` |
| Documents, layout, design | [graph.md](docs/engine/graph.md) | `src/document.rs`, `layout.rs`, `design.rs`, `src/graph/nodes/document/` |
| Video, comps, effects, audio | [graph.md](docs/engine/graph.md) | `src/video.rs`, `comp.rs`, `anim.rs`, `src/graph/nodes/{time,effects,motion,audio}/` |
| Errors | [errors.md](docs/engine/errors.md) | `src/error.rs` |
| Sanity checks | [sanity-audit.md](docs/engine/sanity-audit.md) | `src/sanity.rs` |
| Pitfalls, items 1–83 | [pitfalls.md](docs/engine/pitfalls.md) | — |
| The audio runtime, FLAC | [audio.md](docs/engine/audio.md) | `audio/`, `src/graph/audio.rs` |
| The C interface, and later bindings | [bindings.md](docs/engine/bindings.md) | `bindings/{host,c,apple,android}/` |
| Building, shipping | [building.md](docs/engine/building.md), [shipping.md](docs/engine/shipping.md) | `ci/` |
| A host's guide | [integration.md](docs/integration.md) | — |


The pitfalls are numbered; code and docs name them ("item 12"). Read the items of
an area in full before touching its code.
