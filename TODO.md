# Roadmap — PIXL engine

What is open, what binds, and what was tried and left. What is done is in the
[changelog](CHANGELOG.md) and the docs. Contracts and rules: [CLAUDE.md](CLAUDE.md); how to
contribute: [CONTRIBUTING.md](CONTRIBUTING.md).

**Where this is going:** one engine under a photo editor, a video editor, a
design tool and a music studio, that decides nothing, says what it did, and
gives the same picture every time.

**The order** (the owner, 2027-01-02):

1. [0.24.0](#0240)
2. [PIXL beside other engines](#beside-other-engines)
3. [What is built next](#built-next): LCD text, a PDF writer, the Photoshop effects left
4. [Fast enough](#fast-enough): the budgets still missed, then the fast paths
5. [M4](#m4--music-vectors-and-your-own-effects), then the rest of [the road to 1.0](#the-road-to-10)

Apps are built in their own projects, not here: what they find comes back as fixes.

## 0.24.0

Written 2027-01-02, to be proved and timed:

1. **A frame that stops when told.** A long render reaches the GPU in parts, two waiting at most, the
   `CancelToken` read between them. *Done when* `first_answer`'s "dropped after 5 ms" returns within 5 ms of the
   token on an RTX 5060 and 10 ms on an M2 Pro (before: 6 and 36), a frame not dropped costs under 3 %
   more, and the next frame's bits are unchanged whenever one is dropped.
2. **Measured once, used by every part.** With a cache, what Dehaze and Denoise measure of the whole picture
   is kept, and a part reads only its own neighbourhood. *Done when* four parts of the twelve-op photo cost under 1.3
   times the whole (before: 3.7), a part whose measure is kept under a quarter of it, and every part has the
   whole render's bits. **Left:** where the measure is missing the whole is graded; it should go whole only as
   far as the measuring op.
3. **Work not done twice:** planning only what an edit reaches; a masked group run only where its mask is; optical
   flow, pattern tiles and paint tips kept; smaller first builds of the 3D kernel; wide CPU blurs in one walk. *Done
   when* each has the same bits as before and is timed; one that gains nothing is taken out.

**Before it is released:** every suite on both drivers and the web's, every platform's set, the C header's check,
and the slow tests by themselves: six RAW and model tests take over four minutes each, and one model comparison
wants over 10 GB. One overnight fuzz soak, when the owner says so.

## Beside other engines

The same work, at the same precision or with the difference said in the row, PIXL's exact path beside its fast ones,
and in a real window from launch to the first picture (the owner, 2027-01-02):

| Against | Work |
|---|---|
| GPUI, Vello, Skia | An interface: 2,000 boxes and a page of text, hovered, scrolled, resized; time to the first frame |
| Vello, Skia | 1,000 paths, a dense SVG, a text page scrolled |
| darktable, libvips | A 24 MP RAW developed, graded and written |
| FFmpeg | Three graded 4K tracks |
| Bevy | A 3D scene orbited and edited, with what both engines have |
| resvg | SVG files to pixels: dense, filtered, full of text |
| MuPDF, PDFium | PDF pages opened and drawn: text, vectors, pictures |

*Done when* each loss has its cause and what PIXL takes from it.

## Built next

1. **LCD text and hinting.** Coverage for each of a pixel's three colour stripes, in the stripe order the caller
   states, and a font's own hints at a stated size. For interfaces on ordinary screens: macOS dropped LCD text, and a
   dense screen does not need it. Never on by itself, and refused over a picture that is not opaque, where it has no
   meaning. *Done when* each stripe's coverage equals the area worked out by hand, and hinted stems land on
   whole pixels.
2. **A PDF writer.** Save a PDF whose pages were moved, added, removed, turned or annotated, the untouched pages kept
   as the file had them, and write pages from a graph: shapes and text as such, the rest as pictures. It takes
   its part of [vector export](#vector-export) ahead of M4. *Done when* what is written opens in PIXL and in two
   other readers as the same page.
3. **The Photoshop effects left:** the inner shadow's offset and satin first, which are seen most; then glows from the
   centre, the other bevels, and effects on a group. *Done when* each matches the picture Photoshop saved in the
   file, within a stated tolerance.
4. **SVG and PDF mixed as their viewers mix them.** A see-through fill, a shadow or a soft edge is laid in linear
   light; browsers, resvg, MuPDF and PDFium mix the sRGB codes, so the same file looks a little different there. The
   caller states which, at the import. *Done when* a file stated so matches resvg's picture within 1 code away
   from the edges.
- **Not now:** PDFs locked to a certificate (rare outside companies and governments). Refused by name today.
- **The host's:** HTML inside an SVG (`foreignObject`). A host with a layout engine draws it and hands PIXL the
  picture; the import goes on listing what it skipped, and where.

## Fast enough

A picture passes when the rate holds over the whole run **and** 99 frames in 100 come inside the budget; sound
passes only when every block does. Sessions are `examples/sessions.rs`.

**Missed on an RTX 5060** (2027-01-02, median and 99 in 100, in ms; the desktop took some 45 % of the card):

| Session | Budget | Now | Known of it |
|---|---|---|---|
| A 24 MP photo fitted to 2160 x 1440, twelve ops | 16.7 | 38.9 (43) | Met at half `scale`, 12.1 (14.3). Cache-sized tiles would win 12 % at most and lose it to the blurs' margins |
| Heal | 8.3 | 8.5 (18.6) | Setting a spot down and beginning the next solves twice in one frame: P13 |
| A 4K timeline, scrubbed | 16.7 | 20.0 (24.7) | |
| A mesh added each frame to a 3D scene | 16.7 | 12.9 (19.9) | The reflections' tree is built on one thread, and whole |
| A PSD of 12 layers, first shown | 200 | 233 (244) | 159 the day before: find what the new PSD support costs |

**Met there:** RAW sliders, brush, mask, clone, liquify, smudge, type, layers moved, clips and graded tracks, a 4K
timeline and comp played, 1,000 sprites, 2,000 boxes, 1,000 paths, 3D scenes and 3D in a comp, PDF and SVG pages, text, 32 voices.

**Missed on an M2 Pro** (2027-01-02, one run while a video call took 30 % of the GPU: to be taken again): heal, 50
layers moved, the photo, three graded tracks, a 4K timeline and comp, 1,000 sprites unless one node, 1,000 paths, 3D scenes,
PDF and SVG pages drawn sharp each frame (met when stretched).

**No session yet:** a selection by a model and the edit through it; any use held for ten minutes; a phone.

### The exact path

- **3D:** the reflections' tree on the caller's threads, and moved when a mesh only moves (a traced frame at 1080p takes
  0.4 s); shadow maps, `SceneDepth`, and meshes that are see-through, cut out or cross a near or far plane still have
  the processor place every triangle; the camera alone sent for a move.
- **Nothing drawn under what hides it:** an opaque shape that fills a tile, and a picture that was moved.
- **The start:** from launch to the first picture in 50 to 100 ms; a first picture takes 0.3 to 0.9 s with the driver's
  cache empty. `compiled()` keeps the kernels on Vulkan; Metal needs its own way.
- **Planning:** a played comp plans every frame anew; a curved or scaled node's payload is copied twice.
- **Graphs edited over C** go through JSON: time it, then a typed call for the common edits. No protobuf.
- A source with an ICC profile is read on the processor; several layers blending in one profile each build it each frame.
- `EncodeFrame` of an HDR signal measures its light on the CPU.
- A program of sound remakes every clip when it is compiled again. The CPU runs a group's graph with no cache.
- Not yet looked into: fluid and particles at 1080p (483 and 53 ms, 2026-12-31), WebP written at 24 MP (3.3 s).

**Tried and left, so nobody does it twice:** 16-bit floats between nodes (P1: nothing on an RTX 5060, 6 % on an M2 Pro);
the card's own samplers (P7); 16-byte pixels and textures for sources; a path filed
only under the tiles it draws in; one square root a path; a third frame in
flight.

### Fast paths, each one stated

As solid as the exact path, and built only where that one is at its limit and others are still quicker (D47): an app
blends the two. The caller states each by name, the report says which ran, the exact path is unchanged and is what an export
uses, a fast picture is never kept under an exact one's key, and each has a stated error with a test. One that gains under
a fifth is not built. **There:** a render's `scale` (P2), a page stretched while it moves (P5),
`FastPath::HardwareEdges` (P8), `FastPath::CheckLate` (the exact bits, their check heard of later),
`FastPath::ShadeOnce` (P9), `FastPath::MipTextures`, `FastPath::ReducedStills` (a `DecodeFile` JPEG
alone: a `Still`, as a PDF's photographs are, holds no file to decode small).

| # | Next | What is given up |
|---|---|---|
| P13 | Healing solved on the GPU in 32-bit | Not the same bits as the export |
| P18 | The frame before shown while this one is made | One frame later to the hand |
| P6 | Shapes and glyphs from a few samples a pixel; letters drawn once and laid again at whole pixels | Edges slightly rougher; a letter at the nearest quarter pixel |

**If a number asks for it:** P3 wide effects worked out at a quarter size; P4 dehaze's light from a small
picture; P10 lower shadows, reflections of what is on screen; P11 simpler far meshes; P12 depth sorted a layer; P14 a
half-size RAW while dragging; P15 a smaller motion search; P16 coarser simulations.

## Smaller gaps

Real, and blocking nothing. Each is one pull request with its own test.

| Area | Gap |
|---|---|
| Text | An outline that crosses itself inside one pixel is a little off |
| HDR | No gain-map pair from a graph; over C no call for `measure_light`; no PQ or HLG display write |
| PDF | XFA forms, a layer's `/AS` and `/Configs`, `NoRotate`, vertical forms of a stated font's letters |
| SVG | A filter under a rotation or a shear, an `feImage` of an element, `FillPaint` and `StrokePaint`; `SvgFilter` has no kernel |
| PSD | Text and smart objects arrive as pixels; `convert`'s flat decode says nothing of what it leaves out |
| A host's window | Over C, the display write and the changed rectangle; `on_vulkan` never run against a real host's device |
| Frames | Interlaced 4:2:0 |
| Animation | A Bezier key put where a half would need a handle past its range is refused |
| Time | Equal-power fades of one clip may not overlap |
| Culling | Blur and look-alike measures are tried on made pictures only |
| Tests | `roster_golden` uses a picture that states no colour; `convert_dng`'s report of its bits |

## M4 — Music, vectors and your own effects

**Goal:** the gaps that stop a creative app from being built on it are closed. The
parts are independent: each can land alone.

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

## The road to 1.0

### Wrappers

So that nobody calls a C function by hand: each language has an API of its own over
the C interface, memory, threads, errors and cancelling taken care of (the owner,
2026-12-31). Rust needs none. Today's Node, Swift and Kotlin stop half way: a call
still goes by its name, with JSON.

1. **One generator**, from `pixl.abi.json`, `pixl.calls.json` and
   `engine.schema.json`: a typed function for every call and a type for every request,
   node, edit and report. Missing today: which types each call takes and answers.
   Node moves onto it first, since it has tests.
2. **Swift** (SwiftUI, UIKit, AppKit) and **Kotlin** (Compose, Android Views), from
   their starts in `bindings/`.
3. **Dart** (Flutter), **C#** (WinUI, WPF, Avalonia, MAUI, Unity, Godot) and **Python**.
4. Each with the one thing a language adds by hand: async, streams, and a view that
   shows a picture without a copy, so another app's window (`examples/window.rs`)
   comes first.

*Done when* a program in each opens a photo, grades it and shows it with no name
written as a string.

### Every platform

1. Parity on a device for each of D44's: **Windows** and **Android** on Vulkan,
   **iPhone** and **iPad** on Metal. Then the **web**, on WebGPU and wasm. Its kernels
   are ready: the whole parity suite passes on Dawn, Chrome's WebGPU, within the limits
   every browser guarantees (2026-12-31, RTX 5060; `tools/webgpu`). Left: the Rust and
   Little CMS built for wasm, and Safari's and Firefox's WebGPU.
2. **The codec table's "should work" becomes "tested"**, one platform's own
   decoder and encoder at a time: VideoToolbox, Media Foundation, MediaCodec,
   VA-API.

*Done when* parity passes on every platform listed.

### The freeze

From 1.0 a graph saved by one release loads in every later 1.x, or is refused by
field (D25). An API is frozen only after an app has used it (D18): one, built in
its own project, has shipped on 0.23 or later.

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

These bind contributions. To change one, open an issue first. Numbers not here were carried out or replaced.

| # | Decision |
|---|---|
| D2 | History, snapshots, project files, the render queue and the playback clock are the host's. The engine has `Edit` by UID, a pure `apply_edits` with inverses, and pure queries |
| D3 | `wgpu` on Metal and Vulkan; WebGPU with the web (D44) |
| D5 | PDF/AI through a pure-Rust reader, a stated subset, the rest in `skipped`. EPS is refused beyond its preview |
| D10 | **The four builder types stay** (`ConvertRequest`, `Document`, `Comp`, `Timeline`). *Why:* Plain data with no behaviour; importers and about 80 test files build on them |
| D11 | **serde is required; the `presets` feature goes**. *Why:* The graph is the engine, and a build without it is not PIXL. serde is pure Rust and `serde_json` is always built already |
| D12 | No blanket CPU SIMD; narrow SIMD on CPU-only paths, and only where a CPU path holds back 120 Hz or a high frame rate (D22) |
| D13 | The scope is a True Media Engine, Lightroom to FL Studio; real-time audio has its own runtime (S12) |
| D20 | **Simulations are built-in nodes**; the plug-in interface stays for a host's own. *Why:* They are features to build. The design in [plugins.md](docs/engine/plugins.md) (pure in time, state in a caller-owned cache) carries over |
| D21 | **FLAC is the engine's audio format**, as JXL is its picture format: what PIXL itself stores or caches as audio is FLAC. Other audio codecs stay with the host, which hands in PCM |
| D22 | **SIMD waits.** With the GPU doing the visual work it is added only where a CPU path holds back 120 Hz or a high frame rate (narrows D12) |
| D23 | **No video format.** Lossless intermediates are JXL frames, FLAC and the export manifest; delivery codecs stay with the host |
| D24 | **DX12 is dropped; Windows runs on Vulkan**. *Why:* GPU vendors' Windows drivers include Vulkan, and the kernels already pass on it. A second Windows backend is one more to prove, with no machine to prove it on. The cost: a Windows PC with no Vulkan driver gets no GPU, and its host places the render on the CPU |
| D25 | **No project format and no container.** How a project is packed, saved, versioned and synced is the host's. PIXL reads other people's layered files (PSD, PDF, SVG …) and writes none of its own. It does own what the pieces mean: `Graph` and `Edit` as JSON, with a schema. From 1.0 a graph saved by one release loads in every later 1.x, or is refused by field |
| D26 | **WOFF and WOFF 2.0 are read.** Brotli comes from the `brotli-decompressor` crate, the decoder alone |
| D27 | **On iOS and iPadOS HEIC is decoded by Apple's own decoder** (ImageIO); libheif and libde265 are not linked there. Every other platform, macOS included, stays on libheif. The compile target decides, never a fallback at run time, and the report names the decoder |
| D30 | **Every platform has a declared set that builds for it** (`ci/sets.sh`). What a platform cannot have is left out of its set by name, never at run time |
| D31 | **No model ships with the engine, and none is chosen.** Every feature a model can drive (demosaic, denoise, enhance, upscale, segment, prompt, concept, inpaint, faces, depth, flow) has a port that a client's own implementation plugs into; ONNX Runtime becomes one implementation of it |
| D32 | **Generative models plug in the same way** (pictures and layers, video, audio): the engine defines what is asked and what comes back, as layers of the graph under UIDs. The client makes the call; the engine makes no network request |
| D33 | **The agent path reaches the whole engine**, not the photo alone: any graph, by edits under UIDs |
| D34 | **The engine is not split into crates** (withdraws D29). It is split only if keeping it whole causes an explicit problem |
| D35 | **The engine is public under MPL-2.0.** A badge is asked for in the README, never required |
| D37 | **Every decoder and encoder can be the host's own**, for pictures, video and sound. What does not work is written down ([bring-your-own-codec.md](docs/guide/bring-your-own-codec.md)). What is plugged in is the host's to license |
| D38 | **`pixl-demosaic-v1` is for raw photographs only**, Bayer and X-Trans |
| D39 | **Formulas follow their proofs.** A change to a proved formula changes the proof with it, and a new one is proved |
| D41 | **A release is the source and one C library for each platform**, on GitHub (the owner, 2026-12-30) |
| D42 | **Rust and C are what PIXL supplies** (the owner, 2026-12-30). A Node wrapper over C comes later |
| D43 | **CI is the minimum** (the owner, 2026-12-30): one Linux check on a pull request, the wiki, and the libraries by hand for a release. Nothing is added without the owner |
| D44 | **The platforms are Mac, Windows, Linux, iPhone, iPad and Android, each first-class with binaries of the C library. The web follows, first-class too** (the owner, 2026-12-30). Replaces every earlier line that made one of them lesser |
| D45 | **The host decodes HEIC and AVIF** (the owner, 2026-12-30). libheif is an off-by-default feature and in no library PIXL ships; iPhone and iPad use Apple's ImageIO (D27) |
| D47 | **Exact first, then a fast path beside it** (the owner, 2026-12-31 and 2027-01-02). The exact path is improved until it is at its limit; only there, where others are still quicker, a fast path is built that reaches them. It is first-party: tested, documented and reported like the exact one, chosen by the caller for each render, so an app blends the two. *Why:* never a silent fallback; the exact path stays the oracle and what an export uses |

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
