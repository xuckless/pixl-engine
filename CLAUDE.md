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

## Direction (2026-12-15)

Stabilise, harden, unify — toward one **True Media Engine** capable of powering
Lightroom, Photoshop, After Effects, Premiere Pro / DaVinci, Illustrator /
Procreate, 2D animation, and FL Studio. One typed graph replaces the six
evaluation paths.

- Every edge carries linear PixlRGB; a node may compute inside in a stated
  space.
- Every node has a permanent caller-made UID.
- Every parameter is a curve over time; a constant is a stated constant curve.
- Every node declares the area and the frames it needs.
- Edits are small per-property changes addressed by UID.
- Everything has a third dimension; a 2D layer is the z=0 identity.
- Text is internal (shaping, OpenType); font bytes are the caller's.
- **The CPU is the oracle**: bit-exact, the same at any thread count. **The
  GPU is the workhorse** (80–90% of visual work), held to a stated tolerance
  per op and per graph, not to bit-identity. `wgpu` on **Metal and Vulkan**,
  then tuning for both; WebGPU comes with the web.
- **Platforms:** Mac, Windows, Linux, iPhone, iPad and Android, all first-class,
  each with binaries. The web is next, first-class too: every kernel stays
  WebGPU-conformant WGSL. No code or doc treats one of them as a lesser target.
- **SIMD waits** (2026-12-23). It is added only where a CPU path is measured to
  hold back 120 Hz, a high frame rate or an audio deadline.
- **FLAC is the engine's audio format**, as JXL is its picture format. There is
  no video format, project format or container: those are the host's.
- **Audio / DAW runtime:** real-time FL-style audio shares the `Graph` / `Uid`
  / `Edit` / `Curve` authoring model, but executes on a dedicated compiled,
  stateful, zero-alloc CPU DSP runtime (not the stateless visual frame pull).
- Solve the general case. A special case needs a stated reason.

## State of the tree

- 0.23.0 (2026-12-30) is the first public release: one graph, in Rust and C.
  `convert`, documents, comps and timelines all lower onto `src/graph/`.
- The order now is what is left of M1, 0.24.0 (M3), the 2D and 3D gaps, then M5's
  timed sessions; music, vector export and the host's own effects come later
  (TODO.md, "The order"). Apps are built in their own projects.
- The GPU executor holds parity on Vulkan (RTX 5060) and Metal (M2 Pro). DX12
  is dropped: Windows runs on Vulkan (TODO.md D24), not yet tried there.
- Every node kind is held to its numbers by a test. A new one comes with a test
  that fails when its output is 3% wrong: "present" is not "proven".
- Its kernels hold parity on Chrome's WebGPU too (`webgpu-mirror`,
  `tools/webgpu/mirror.mjs`); the engine is not built for wasm yet.
- One crate (D34). No model is built into it: a client brings its own through
  three ports ([model-ports.md](docs/engine/model-ports.md)).
- **PIXL supplies Rust and C only** (D42): the source, and one C library for each
  platform ([shipping.md](docs/engine/shipping.md)). Wrappers over C come next
  (TODO.md "Wrappers"); Node's is built, not published. Nothing has run on an iPhone, iPad or Android device yet.
- **libheif is an off-by-default feature** (D45): the host decodes HEIC and AVIF.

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


## The numbered items, one line each ([pitfalls.md](docs/engine/pitfalls.md))

Read the item in full before touching the code it names.

- **Pipeline and colour:** 1 pipeline order · 7 alpha never enters the colour
  engine · 12 one rounding to the output depth · 13 `Dither::None` is not a new
  path · 14 Assign builds its profile from the assigned space · 21 the analytic
  path is lcms2 transcribed · 22 8-bit egress among 255 step points · 31 a tone
  map's operator runs after the ingest · 71 the master's limits move only what
  they hold down · 76 Rec.2020 is a signal's primaries, PixlRGB the working
  space's · 79 an embedded profile must
  describe the pixels' colour model (refused by field).
- **Grade, masks, regions, threads:** 15 identities are bit-exact · 16 a mask
  reads the layer's input · 17 geometry is normalised · 18 a masked group crops
  by its reach · 19 a region is the full render, cut · 20 `threads` never
  changes a sample · 28 cancel checks never change a sample · 53
  `par::map_ranges_min` can hand out empty runs · 81 a smoothed op's field
  at a negative sample; an HSV read decides on the in-gamut copy, never
  clamps · 82 reaches add along the run, a mask beside its ops takes the
  wider (`RegionReport::reach`).
- **Geometry and retouch:** 32 lateral CA in the source's primaries (camera
  planes) · 33 straighten through `warp::warp` · 34 a heal's coarse levels ·
  35 a region with a retouch decodes more · 36 a fill's randomness is keyed ·
  61 a warp's sampler answers per pixel.
- **Codecs and libraries:** 2 `uses_original_profile` lossless only · 3
  libjxl distance before lossless · 4 libjxl buffers · 5 native-endian 16-bit ·
  6 HEIF samples right-aligned · 8 JPEG APP order · 11 HEIF through libheif's C
  API · 29 libheif's wrong item ID · 42 libjxl declarations committed · 52 a JXL
  tile's bit depth · 62 a grid tile per encoder · 63 libheif read strictly · 64
  AVIF 1 thread ≠ 2 · 65 libheif told the range · 66 libavif's ISO
  denominators · 67 libheif writes the Exif offset · 73 libheif stays open ·
  80 a caller's file is written through `atomic_write`, never `fs::write`.
- **GPU:** 83 Metal compiles WGSL with fast math, so an error-free transform
  goes through the opaque word.
- **JPEG reconstruction:** 23 the coefficient callback inside libjpeg · 24 the
  fidelity term skips DC.
- **Models:** 9 a model never sees linear light as it stands: an encoded space, or PixlRGB through a stated curve · 10 ONNX Runtime once per
  process · 25 ort cannot be asked twice after a failure · 26 Windows DLLs
  beside the runtime · 27 a model package's version is its content's · 37 mask
  polarity stated · 38 a fixed grid never enlarges a small crop · 39 one session
  guard at a time · 40 the embedding's bytes are a format · 41 a session's
  digest is guarded · 59 runs stop only through `run_until_cancelled` · 78 a part
  plane's left is the subject's or the image's, stated.
- **RAW and LibRaw:** 43 Scene's demosaic vs rawler · 44 Markesteijn's tiles ·
  45 no C++ exception reaches Rust · 46 `LIBRAW_NOTHREADS` undefined · 47
  levels final after `unpack` · 48 LibRaw reads no DNG · 49 the MakerNote stays
  with the RAW · 55 a band runs the whole frame's arithmetic · 56 the banded
  denoise · 57 the shim owns LibRaw's stream · 58 fuzzers need clang-built
  LibRaw · 60 pixl_libraw built one way · 77 a learned demosaic sees its own
  pattern from every window's origin (a PIXL student's trained phase is placed inside its exported graph; a noise map is per photosite, `Measured` read once over the whole area).
- **DNG:** 50 a DNG's levels are the spec's · 51 value maps always run,
  OpcodeList3 never · 54 OriginalRawFileDigest is MD5 of the tag's data · 74 an
  opcode list is planned whole.
- **Camera colour:** 68 a profile is baked one way · 69 the colour-matrix path
  balances in camera space · 70 the sweep's lists are the database · 75 a
  database version is frozen, names match exactly.
- **Master cache:** 72 a field before the seam joins the cache's record.
