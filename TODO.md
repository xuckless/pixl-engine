# Roadmap — PIXL engine

The live roadmap, written 2026-12-30, reordered 2026-12-31 (D46). The contracts and rules are in
[CLAUDE.md](CLAUDE.md); how to contribute is in
[CONTRIBUTING.md](CONTRIBUTING.md).

**Where this is going:** one engine under a photo editor, a video editor, a
design tool and a music studio, that decides nothing, says what it did, and
gives the same picture every time.

| | Milestone | What it gives | Size |
|---|---|---|---|
| **[M1](#m1--proven-and-public)** | Proven and public | Read, build and trust it | **Public 2026-12-30.** Left: values, a fuzz soak: S |
| **[M2](#m2--the-gpu-tested)** | The GPU, tested | The same picture on Vulkan and Metal | **Passed 2026-12-30** on both drivers |
| **[M3](#m3--0230)** | 0.23.0, then 0.24.0 | Depend on a released version | 0.23.0: 2026-12-30. 0.24.0: M |
| **[2D and 3D](#2d-and-3d-complete)** | The known rendering gaps, closed | Nothing a picture needs is missing | M |
| **[M5](#m5--the-road-to-10)** | The road to 1.0 | Fast by measured numbers, on every platform, with an API that holds | L |
| **[M4](#m4--music-vectors-and-your-own-effects)** | Music, vectors and your own effects | Their gaps closed | L. Later |

**Now, in this order (D46):** what is left of M1, 0.24.0, the 2D and 3D gaps, then
M5's sessions timed on the RTX 5060. S, M and L compare the milestones with each
other; they are not dates. Apps are built in their own projects, not here: what they
find comes back as fixes.

## Where it stands, 2026-12-30

| | State |
|---|---|
| One graph under photo, video, design, text, 3D and sound | Built |
| Suite, `gpu` + `enhance` | Linux, 2026-12-30: 2,177 passed, 2 failed, both tests since fixed (a race, and a comparison at unequal sizes). An M2 Pro, its first full run, without `enhance`: 1,998 passed, 4 failed, none a wrong sample |
| Values, not only "it renders" | All 396 tests lost in the move to the graph are sorted: ported, already covered, or retired with a reason |
| Proofs | 248 theorems in Lean 4: the working space, the curves, the tone maps, the grade's formulas, Rec.709 and Y′CbCr |
| GPU against CPU | 2026-12-30: every case passes on an RTX 5060 (Vulkan, driver 620.85.02) and an M2 Pro (Metal, macOS 27.3), whole camera files included, and again with validation on |
| Your decoder and encoder | From Rust and C. FFmpeg tested, every other one on paper only ([the list](docs/guide/bring-your-own-codec.md#decoders-and-encoders-by-platform)) |
| Public CI | One Linux check on a pull request, and the C library for every platform by hand (D43) |
| Known flaws in dependencies | None in what the engine links, 2026-12-30: serde_json updated. rustybuzz and ttf-parser are sound but no longer maintained (M4). Dependabot watches the rest |
| Fuzzing | 31 targets. The last soak was before the repository was public; the next is M1's |
| Platforms (D44) | Linux: every suite. Mac: every suite but the model ones, and Metal. Windows: the unit tests. iPhone, iPad and Android: built, never run on a device. Web: not started |
| Speed at 120 Hz, 4K playback, live sound | Never measured |
| An app on it | None yet |

## M1 — Proven and public

**Goal:** a stranger can read it, build it and believe it.

**Done 2026-12-30:** the repository is public under MPL-2.0, from one clean
commit, with hosted runners only, no secret and no private photograph; the docs
are its wiki, written from `docs/` by `ci/wiki.mjs`; PSD layers, TIFF pages and
a font's looping charstrings are bounded; every orientation has its values.

**Left:**

1. **Values for what still has none.** Expected values come from a closed form, a
   specification or a reference file, never from what the engine prints.
2. **One overnight fuzz soak**, every target, and every suite with real models.

**Not in it:** a release, new features, GPU parity (M2).

**Done when:** 0 failures, and every node
family has a test that fails when its numbers are wrong.

## M2 — The GPU, tested

**Goal:** the GPU's picture is the CPU's, within each kernel's stated tolerance,
on both drivers that ship.

**Done 2026-12-30:** 0 misses on an RTX 5060 (Vulkan) and an M2 Pro (Metal),
every orientation and the whole camera files included, and again with
`PIXL_GPU_VALIDATE=1`. What a kernel got wrong (PQ, the PPG demosaic on Metal)
was fixed in the kernel; no tolerance was widened.

**It stays true by:** a run on both before every release that changed a kernel.

**Not in it:** tuning for speed (M5); Windows, iPhone, iPad and Android, which are M5's.

## M3 — 0.23.0

**0.23.0** is the first public release, in Rust and C, with a library for every
platform (D44).

**0.24.0** is what 0.23.0 left out:

1. **The API pass:** one name per idea; units and refusals on every public item;
   nothing public that need not be.
2. **What builds where** (D30): codecs, RAW, ONNX and GPU as Cargo features with a
   named set per platform (D44). The web's needs Little CMS, which is C, built
   for wasm.
3. **The C header is a contract:** versioned, documented, checked for breaks in
   CI. Other languages are generated from it, not written by hand.
4. **A worked example for every port:** a decoder, an encoder, an effect in Rust, a model,
   and a generative model whose answer lands as layers.
5. **A Node wrapper over the C interface.**

**Not in it:** new features; bindings beyond Node's; the frozen API (that is 1.0).

**0.24.0 is done when** each declared set builds in CI, a break in the header
fails it, and M2's parity holds on the released commit.

## 2D and 3D, complete

**Goal:** no known gap is left in what a picture, a layout or a scene can show.

**3D**

1. **The environment as the background**, seen through the camera's lens.
2. **Reflections of the scene in itself.**
3. **glTF:** the second set of texture coordinates, `KHR_texture_transform`,
   `KHR_materials_emissive_strength` and sparse accessors.

**2D**

1. **Previews:** `Crop` at a proxy scale. A warp or push on text spans the letters.
2. **Layout:** a vector layer hugs its shape, not its canvas.
3. **Design:** canvas margins for an aspect ratio; editing a vector network's
   points; shared style look-ups; a second token of one name refused.
4. **SVG in:** `refX` and `refY`.
5. **GPU:** the count of clamped samples.

**Done when** each has a test of its values, and what draws has GPU parity on the
RTX 5060.

## M4 — Music, vectors and your own effects

**Goal:** the gaps that stop a creative app from being built on it are closed. The
parts are independent: each can land alone. Not started until M5's numbers are in.

### Music

There: synth, sampler, patterns on a tempo map, automation, eq, filter,
compressor, limiter, gate, delay, reverb, chorus, distortion, sends, the host's
own plug-ins, FLAC, a player that never allocates.

1. **MIDI files in and out** (Standard MIDI File 0 and 1): notes, tempo, meter,
   pitch bend, sustain and controllers. What is not taken is listed, not dropped.
2. **Swing and quantise** as pure edits on a pattern, with a stated strength.
3. **Bounce:** a program rendered offline is the live player's output sample for
   sample, whole and by stem.
4. **One duck:** `AudioDuck` and the runtime's compressor key the same way, so a
   mix sounds the same live and exported (today a voice on one of two channels
   ducks 6 dB more live).
5. **Loudness:** integrated, short-term and true peak by ITU-R BS.1770-5, against
   its published test signals.

*Not in it:* devices, MIDI ports, VST3, CLAP and AU (the host's, for good);
instrument libraries; notation.

*Done when* a four-minute song goes from a MIDI file to FLAC twice with the same
bytes, live and offline agree sample for sample, and the player allocates
nothing.

### Vector export

There: SVG, PDF and Lottie in; Lottie out.

1. **SVG out** from a graph's shapes, text (as outlines or as text), strokes,
   gradients, patterns, clips, masks, groups and blend modes.
2. **PDF out** for the same set: outlines or embedded fonts, RGB or the caller's
   CMYK profile, bleed and trim boxes.
3. **What a format cannot say is stated:** `Refuse`, `Rasterise { ppi }` or `List`,
   chosen by the caller, never by PIXL.

*Not in it:* writing `.ai`, `.psd` or EPS; animated SVG; PDF forms.

*Done when* each fixture exported, read back by PIXL **and** by a reader that is
not PIXL, renders within a stated bound of the original, and a file with nothing
unsupported in it holds no pixels.

### Your own effects

There: a CPU effect in Rust (`PluginOp`), scheduled, cached and checked like a
built-in one. It has no GPU kernel and cannot be written from C.

1. **From C:** ports, parameters, reach, time and evaluation as callbacks beside
   the frame-source ones.
2. **On the GPU:** a WGSL kernel with stated bindings, reach and tolerance.
   Without one the node is refused on the device or named in `cpu_nodes`, as
   now; it never falls back.
3. **Held to the same rules:** a harness a plug-in's author runs, for region
   equals full, any thread count, a number in every sample, CPU against GPU.
4. **Two worked examples** built in CI: one CPU effect in C, one GPU effect.

*Not in it:* a marketplace, a sandbox, loading a library from disk (the host
does that), OpenFX and After Effects plug-ins.

*Done when* a program outside this repository adds an effect in C, runs it on
both devices, and the harness passes.

### Text's libraries

rustybuzz and ttf-parser have no maintainer since 2026. Text moves to their
successors (harfrust and skrifa are the candidates), glyph for glyph.

*Done when* every shaping test passes unchanged and `deny.toml` ignores nothing.

## M5 — The road to 1.0

**Goal:** fast enough, the same everywhere, and an API that holds.

### Fast enough

Numbers in place of hopes. None of these has ever been measured.

| Session | Budget |
|---|---|
| A 45 MP RAW, a slider dragged | 16 ms a frame at screen size |
| A 50-layer document, a brush | 8.3 ms (120 Hz) |
| A ten-layer 4K comp, played | 41 ms (24 fps) |
| A three-track 4K timeline with a transition | 41 ms, the host's decode apart |
| 32 voices with effects, live | under half of a 128-frame block |

1. Each session is a script. It reports time a frame, peak memory and every node
   that ran on the CPU.
2. The worst three are fixed, then all five are run again. Likely: decoded frames
   taken on the GPU without a copy (NV12, P010), GPU textures, narrow SIMD. None
   is started before a number asks for it (D14, D22).

*Not in it:* speed nobody measured.

*Done when* the table has an RTX 5060 and an M2 Pro column, and each budget is
met or its miss is explained.

### Inside another app's window

So that an app can put a picture on screen without copying it:

1. `wgpu` 31.
2. A `GpuSession` on a device the host already owns.
3. A finished picture in the display's own primaries, alpha premultiplied.

*Done when* an example in this repository renders on a device it was handed.

### Every platform

1. Parity on a device for each of D44's: **Windows** and **Android** on Vulkan,
   **iPhone** and **iPad** on Metal. Then the **web**, on WebGPU and wasm.
2. **The codec table's "should work" becomes "tested"**, one platform's own
   decoder and encoder at a time: VideoToolbox, Media Foundation, MediaCodec,
   VA-API.

*Done when* parity passes on every platform listed.

### The freeze

From 1.0 a graph saved by one release loads in every later 1.x, or is refused by
field (D25). An API is frozen only after an app has used it (D18): one, built in
its own project, has shipped on 0.23 or later.

## Smaller gaps

Real, found, and blocking nothing. Good first contributions; each is one pull
request with its own test.

| Area | Gap |
|---|---|
| Measuring | Statistics weighted by a mask. A report that names which nodes made a region inexact |
| Sharpness | Focus, motion blur and look-alike measures, for culling: they went with the old file calls |
| Animation | Insert or move a key keeping the curve; automatic handles; a path as a motion curve. Today the host does this and sends the whole curve |
| Time | Reading a timecode back; equal-power fades |
| Merging | HDR merge and focus stack say how much of each frame they used |
| Frames | Camera log curves by name (Apple Log, S-Log3, V-Log, LogC). Planar RGB; Y410, `r210`; interlaced fields |
| Camera colour | A per-camera accuracy table |

## Never

- **A default, a guess or a fallback.** The caller states it or the field is refused.
- **A video codec, a container, a project format, a render queue, a device.**
  They are the host's (D2, D23, D25).
- **A network request.**
- **Raw video development.** `pixl-demosaic-v1` is for raw photographs; a camera
  maker's SDK develops its own footage.

## Open

1. **How the Rust crate is released**: on crates.io, or as git tags only.
2. **A Windows machine with a GPU**, for one run before 1.0.
3. **A RAW developed with `Develop` and written with `Preserve`**: refused at
   `validate` by `color`, or written in the develop's own sRGB?

## Decisions

These bind contributions. To change one, open an issue first.

Locked 2026-12-14 and 15:

| # | Decision |
|---|---|
| D1 | Every feature of the port moves onto the graph; none is dropped |
| D2 | History, snapshots, project files, the render queue and the playback clock are the host's. The engine has `Edit` by UID, a pure `apply_edits` with inverses, and pure queries |
| D3 | `wgpu` on Metal and Vulkan first (DX12 was here until D24), then tuning for both. WebGPU with the web (D44) |
| D4a | A clean break: `convert`'s request and bytes are not held; a moved output is recorded with its reason |
| D5 | PDF/AI through a pure-Rust reader, a stated subset, the rest in `skipped`. EPS is refused beyond its preview |
| D9 | Two crates: a core with no C dependency (graph, nodes, CPU oracle, GPU executor) and a codecs crate (decoders, encoders, RAW, DNG, gain maps, transcodes), on by default for desktop. The core's `PixelSource` takes decoded pixels with their colour stated (see D34) |
| D12 | No blanket CPU SIMD; narrow SIMD on CPU-only paths |
| D13 | The scope is a True Media Engine, Lightroom to FL Studio; real-time audio has its own runtime (S12) |

2026-12-23:

| # | Decision |
|---|---|
| D19 | **Features first, in a sprint; then everything is stabilised.** Live brushes, the audio runtime, simulations, deep compositing and the bindings are part of 1.0 |
| D21 | **FLAC is the engine's audio format**, as JXL is its picture format: what PIXL itself stores or caches as audio is FLAC. Other audio codecs stay with the host, which hands in PCM |
| D22 | **SIMD waits.** With the GPU doing the visual work it is added only where a CPU path holds back 120 Hz or a high frame rate (narrows D12) |
| D23 | **No video format.** Lossless intermediates are JXL frames, FLAC and the export manifest; delivery codecs stay with the host |
| D26 | **WOFF and WOFF 2.0 are read.** Brotli comes from the `brotli-decompressor` crate, the decoder alone |
| D27 | **On iOS and iPadOS HEIC is decoded by Apple's own decoder** (ImageIO); libheif and libde265 are not linked there. Every other platform, macOS included, stays on libheif. The compile target decides, never a fallback at run time, and the report names the decoder |
| D25 | **No project format and no container.** How a project is packed, saved, versioned and synced is the host's. PIXL reads other people's layered files (PSD, PDF, SVG …) and writes none of its own. It does own what the pieces mean: `Graph` and `Edit` as JSON, with a schema. From 1.0 a graph saved by one release loads in every later 1.x, or is refused by field |

2026-12-26:

| # | Decision |
|---|---|
| D28 | **Rust first, then the C library** (D42, D44) |
| D29 | **Many crates, split before that release**, so a project takes what it uses (widens D9's two). Withdrawn by D34 |
| D30 | **Every platform has a declared subset that builds for it**: macOS, iOS, iPadOS, Windows, Linux, Android and wasm. What a platform cannot have is left out of its subset by name, never at run time. wasm is a build target again for its subset (widened by D44) |
| D31 | **No model ships with the engine, and none is chosen.** Every feature a model can drive (demosaic, denoise, enhance, upscale, segment, prompt, concept, inpaint, faces, depth, flow) has a port that a client's own implementation plugs into; ONNX Runtime becomes one implementation of it |
| D32 | **Generative models plug in the same way** (pictures and layers, video, audio): the engine defines what is asked and what comes back, as layers of the graph under UIDs. The client makes the call; the engine makes no network request |
| D33 | **The agent path reaches the whole engine**, not the photo alone: any graph, by edits under UIDs |
| D34 | **The engine is not split into crates** (withdraws D29). It is split only if keeping it whole causes an explicit problem |

2026-12-29:

| # | Decision |
|---|---|
| D35 | **The engine is public under MPL-2.0.** A badge is asked for in the README, never required |
| D36 | **The C interface is the one foundation for other languages.** (D42) |
| D37 | **Every decoder and encoder can be the host's own**, for pictures, video and sound. What does not work is written down ([bring-your-own-codec.md](docs/guide/bring-your-own-codec.md)). What is plugged in is the host's to license |
| D38 | **`pixl-demosaic-v1` is for raw photographs only**, Bayer and X-Trans |
| D39 | **Formulas follow their proofs.** A change to a proved formula changes the proof with it, and a new one is proved |
| D40 | **After going public: the GPU tested, 0.23.0, then music, vector export and the host's own effects, then 1.0. Apps are built in their own projects** (2026-12-30). This ends "no new features until the release" of 2026-12-27 |
| D46 | **The order is M1, 0.24.0, the 2D and 3D gaps, then M5's sessions timed on the development PC; M4 after them. No song, illustration or effect is made to try the engine out: that comes later** (the owner, 2026-12-31). Replaces D40's order |
| D41 | **A release is the source and one C library for each platform**, on GitHub (the owner, 2026-12-30) |
| D42 | **Rust and C are what PIXL supplies** (the owner, 2026-12-30). A Node wrapper over C comes later |
| D43 | **CI is the minimum** (the owner, 2026-12-30): one Linux check on a pull request, the wiki, and the libraries by hand for a release. Nothing is added without the owner |
| D44 | **The platforms are Mac, Windows, Linux, iPhone, iPad and Android, each first-class with binaries of the C library. The web follows, first-class too** (the owner, 2026-12-30). Replaces every earlier line that made one of them lesser |
| D45 | **The host decodes HEIC and AVIF** (the owner, 2026-12-30). libheif is an off-by-default feature and in no library PIXL ships; iPhone and iPad use Apple's ImageIO (D27) |

Made 2026-12-23, and open to revision:

| # | Decision | Why |
|---|---|---|
| D10 | **The four builder types stay** (`ConvertRequest`, `Document`, `Comp`, `Timeline`) | Plain data with no behaviour; importers and about 80 test files build on them |
| D11 | **serde is required; the `presets` feature goes** | The graph is the engine, and a build without it is not PIXL. serde is pure Rust and `serde_json` is always built already |
| D14 | **Only GPU textures come after 1.0** (narrowed by D19; SIMD is D22) | They are tuning |
| D15 | **`Expand` splits**: expansion before the grade, the peak limit as its own node after the resize | The grade needs the headroom first and the limit must see the final pixels. One node cannot be in both places |
| D16 | **A conversion that changes nothing copies its samples**, HDR and F16 included; the PQ bound is not relaxed | Item 15: identities are bit-exact |
| D17 | **`ModelSpace::SourceEncoding` is removed** | Every graph image is linear PixlRGB, so the graph can only refuse it. Its tests move to `Srgb` with a measured bound |
| D18 | **0.23.0 before 1.0** | An API is frozen after a host has used it |
| D20 | **Simulations are built-in nodes**; the plug-in interface stays for a host's own | They are features to build. The design in [plugins.md](docs/engine/plugins.md) (pure in time, state in a caller-owned cache) carries over |
| D24 | **DX12 is dropped; Windows runs on Vulkan** | GPU vendors' Windows drivers include Vulkan, and the kernels already pass on it. A second Windows backend is one more to prove, with no machine to prove it on. The cost: a Windows PC with no Vulkan driver gets no GPU, and its host places the render on the CPU |

## Rules that hold until 1.0

- A replaced path is deleted, not deprecated.
- No implicit state: a mode is one enum, its data on its variant, every match
  exhaustive.
- Every public item has a doc comment: what it does, units, what is refused.
- Docs follow the code in the same commit.
- "Present in the tree" is not a status. A row is done when its gate has run,
  with the date.

## Testing notes

- Building and testing: [building.md](docs/engine/building.md).
- GPU tests skip and pass where there is no GPU, which proves nothing. Set
  `PIXL_GPU_REQUIRED=1`. `--profile ci` turns validation off;
  `PIXL_GPU_VALIDATE=1` turns it on.
- `pq_test.avif` and `hlg_test.avif` are the regenerated HDR fixtures; the
  `.heic` pair is for read-path tests only.

## Parked

Splitting the engine into crates (D34). GPU textures and SIMD, until M5 shows a
need (D14, D22). BiRefNet shipping (closed, decision 47), pixl-enhance's
fine-tune (closed, not shipped, decision 48), segmentation and parts (parked,
decision 45).
