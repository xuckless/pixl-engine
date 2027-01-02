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
| Values, not only "it renders" | Each node kind's output was made wrong by 3% on purpose (2026-12-31): for 141 of 156 kinds a test failed. The other 15 answer a measurement or a file, which this could not alter, or were altered only in their pose; they have tests of their numbers by name |
| Proofs | 248 theorems in Lean 4: the working space, the curves, the tone maps, the grade's formulas, Rec.709 and Y′CbCr |
| GPU against CPU | 2026-12-31: every case passes on an RTX 5060, and on the same card through Chrome's WebGPU. 2026-12-30: on an RTX 5060 (Vulkan, driver 620.85.02) and an M2 Pro (Metal, macOS 27.3), whole camera files included, and again with validation on |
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

1. **The API pass.** Done 2026-12-31: one name per idea, one spelling, no hidden
   default or sentinel; every public item says its unit, range and refusals.
2. **What builds where** (D30). Done: codecs, RAW, ONNX and GPU are Cargo features with
   a named set per platform (D44), each checked by `ci/sets.sh`. The web's set
   compiles on Linux; Little CMS built for wasm is the web's own milestone.
3. **The C header is a contract.** Done: numbered, described in `pixl.abi.json`, and a
   break fails CI.
4. **A worked example for every port.** Done: a decoder, an encoder, an effect, a model
   and a generative model whose answer lands as layers.
5. **A Node wrapper over the C interface.** Done, not published: the first of the
   [wrappers](#wrappers).
6. **A frame that stops when told** (asked for by the owner, 2027-01-02; before the release). Today a render hands
   the GPU its whole chain at once, so a `CancelToken` set after that should have to wait the chain out:
   on a 24 MP photo with twelve ops, some 40 ms in which the next drag waits behind a picture nobody will see.
   To build: a long chain handed over in parts, no more than two of them waiting on the device, the token looked at
   between them, so that a dropped frame gives the device back within about one part. Short frames
   stay one part. No sample changes. First, the row that times it as it is (`first_answer`, "dropped after 5 ms"):
   *done when* that row returns within 5 ms of the token on an RTX 5060 and 10 ms on an M2 Pro, a frame not
   dropped costs under 3 % more, and a test drops frames at many moments and finds the next one's bits unchanged.

7. **Measured once, used by every part** (asked for by the owner, 2027-01-02; before the release). Dehaze and Denoise
   measure the whole picture, so a grade with one of them makes the whole of it for any `roi` (`reach_of`): on an
   M2 Pro 512 x 512 of the twelve-op photo takes 130 ms, as all of it does, and its four quarters 499. What they
   measured is kept already, but the plan does not ask for it. To build: the plan looks for the kept value first
   and, where it is there, reads the part grown by the ops' own windows; where it is not, the whole goes only as far
   as the measuring op, and the ops after it run on the part. A change before the measuring op (exposure, in that
   row) still measures again, once a change and not once a part; a change after it does not. The value is the
   whole picture's, never a part's, so no sample changes. *Done when* `first_answer`'s four parts cost under 1.3 times
   the whole, a part whose measure is kept under a quarter of it (a row to add: a slider after Dehaze), and a test finds
   every part, kept or not, equal to the full render's bits.

**Not in it:** new features; bindings beyond Node's; the frozen API (that is 1.0).

**0.24.0 is done when** a dropped frame stops and a part is measured once as stated above, each declared set builds in CI, a break in the header
fails it, and M2's parity holds on the released commit.

## 2D and 3D, complete

**Goal:** no known gap is left in what a picture, a layout or a scene can show.

**Done 2026-12-31**, each with a test of its values, and what draws with GPU parity
on the RTX 5060:

- **3D:** the environment as the background, through the camera's lens; reflections
  of the scene in itself, one traced bounce; in glTF a second set of texture
  coordinates, `KHR_texture_transform`, `KHR_materials_emissive_strength` and sparse
  accessors.
- **2D:** every picture and length made at a preview's own scale; a warp or push on
  text spans its letters; a vector layer hugs its shape; margins from an aspect ratio;
  a vector network's points edited; where a token is used; a second token of one name
  refused; in SVG `refX`, `refY`, markers, `paint-order` and `non-scaling-stroke`; a
  dash stays open and a butt end is antialiased.
- **Dropped:** a count of clamped samples on the GPU. It would read back from every
  kernel to say what `sanity` already refuses.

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

Numbers in place of hopes: first taken 2026-12-31, on an RTX 5060.

| Session | Budget | On the GPU, median (99 in 100), 2027-01-01 |
|---|---|---|
| A RAW, a slider dragged | 16.7 ms (60 a second) at screen size | **Met**: exposure 1.2 ms (2.6), clarity 7.4 (9.7) |
| A 24 MP photo, twelve ops live | 16.7 ms (60 a second) | **Met** at half size, 12.5 ms (16.1); **missed** at full, 38 (41): 24 million pixels at full precision through 89 passes |
| A 50-layer document, a brush | 8.3 ms (120 a second) | **Met**: 0.6 ms (1.8) |
| A layer moved, of 10 and of 50 | 16.7 ms (60 a second) | **Met**: 2.9 ms (4.3) and 6.1 (7.9) |
| Masks, clone | 8.3 ms (120 a second) | **Met**: 1.6 ms (3.2), 2.5 (4.9) |
| Heal | 8.3 ms (120 a second) | **Missed** by a little, 8.7 ms; 99 in 100 come in 16.6, where a spot is set down and the next begun, two solves in one frame |
| One 4K clip played | 33.3 ms (30 a second), the host's decode apart | **Met**: 5.7 ms (6.8); P010 10.2 (11.8) |
| Three graded 4K tracks played | 33.3 ms (30 a second) | **Met**: 15.8 ms (19.1) |
| The same at 1080p | 16.7 ms (60 a second) | **Met**: 8.0 ms (9.1) |
| A three-track 4K timeline with a transition | 33.3 ms (30 a second) | **Met**: 19.1 ms (23.4) |
| A ten-layer 4K comp, played | 33.3 ms (30 a second) | **Met**: 10.0 ms (12.8) |
| 100, 500 and 1,000 sprites, 1080p | 16.7 ms (60 a second) | **Met**: 1.4 ms (3.4), 4.6 (6.2), 9.1 (12.3) |
| 200 and 1,000 vector paths, a point dragged | 16.7 ms (60 a second) | **Met**: 2.8 ms (4.0), 9.5 (11.1) |
| The same, panned and zoomed | 16.7 ms (60 a second) | **Met**: 3.9 ms (6.0), 12.7 (16.2) |
| A 3D scene turned in a viewport, 1080p | 16.7 ms (60 a second) | **Met**: 3.7 to 5.6 ms (5.0 to 7.1), with shadows 5.2 to 6.4 (7.0 to 8.1); with the hardware's edges (P8) 4.0 to 4.7 (5.6 to 6.4), with shadows 4.5 to 5.3 (6.6 to 6.9) |
| A 3D scene built: a mesh moved, a colour dragged, a mesh added | 16.7 ms (60 a second) | **Met**: 7.7 ms (13.1), 7.6 (9.5); one added each frame, from 50 meshes to some 350, 13.4 (20.3): **missed** once the scene is large |
| 3D layers in a played 1080p comp | 33.3 ms (30 a second) | **Met**: 3.2 ms (4.7), sorted by depth 6.0 (7.7); with lit meshes 6.3 (8.5) |
| The same at 4K | 33.3 ms (30 a second) | **Met**: 10.6 ms (14.1); with lit meshes 23.4 (26.7); sorted by depth the rate holds at 24 but 99 in 100 come in 44, **missed** where the layers cross (an earlier "met" timed 60 frames and never reached them) |
| A PDF and an SVG page, first shown | 200 ms | **Met**: 135 ms (142), 25 (29); they were over 10 s |
| The same pages, panned and zoomed | 16.7 ms (60 a second) | **Met**: 7.9 ms (9.7), 9.3 (11.2) |
| A page of text, scrolled | 16.7 ms (60 a second) | **Met**: 3.0 ms (5.9) |
| 32 voices with effects, live | under half of a 128-frame block | **Met**: 0.17 ms, 0.63 at worst, of 1.33 |

The card was not free: the desktop and a terminal took 35 to 45 % of it while these were
taken, so they read high. Two builds are compared turn about, never run after run.

A picture passes when the rate holds over the whole run **and** 99 frames in 100 come
inside the budget (the owner, 2026-12-31). Sound passes only when every block does: a
late one is a click.

**On an M2 Pro** (Metal, 16 GB, 2027-01-01; all 56 GPU tests pass on it). Median, and 99 in 100, in ms:

| Session | Budget | M2 Pro | |
|---|---|---|---|
| A PDF page and an SVG page, first shown | 200 | 150 (151), 37 (39) | **Met** |
| The same, panned and zoomed | 16.7 | 18.3 (22.9), 21.6 (28.1); the kept picture stretched, 2.3 (5.3) | **Missed** by a little drawn sharp each frame, **met** stretched (P5) |
| A page of text, scrolled | 16.7 | 4.6 (10.6) | **Met** |
| Vector paths, a point dragged: 200, 1,000 | 16.7 | 6.4 (26.9), 15.3 (36.2) | The rate holds, 99 in 100 **missed** |
| The same, panned and zoomed | 16.7 | 8.8 (23.3), 22.1 (37.3) | **Missed** |
| Brush, mask, liquify, clone, smudge, type | 8.3 | 0.8 (1.5), 5.0 (6.2), 3.5 (6.2), 3.2 (5.7), 0.5 (3.9), 2.5 (4.8) | **Met** |
| Heal | 8.3 | 7.1 (14.0) | 99 in 100 **missed**, as on the RTX 5060 |
| A layer moved, of 10 and of 50 | 16.7 | 7.8 (12.4), 21.9 (29.0) | **Met** at 10; **missed** at 50 |
| One 4K clip, NV12 and P010 | 33.3 | 17.7 (19.4), 28.4 (31.1) | **Met** |
| Three graded tracks, 1080p and 4K | 16.7, 33.3 | 16.3 (17.5), 49.1 (54.6) | The 1080p rate holds, 99 in 100 **missed** by a little; 4K **missed** |
| A 4K timeline; a ten-layer 4K comp | 33.3 | 56.2 (67.1), 36.6 (43.2) | **Missed** |
| 100, 500 and 1,000 sprites | 16.7 | 3.2 (6.2), 10.3 (16.7), 19.8 (24.8) | **Met** at 100 and 500 |
| A 3D scene turned | 16.7 | 11.1 to 20.0 (12.7 to 25.3) | **Missed**, but for ten meshes and for meshes around the camera |
| The same with the hardware's edges (P8) | 16.7 | 10.1 to 15.8 (12.0 to 16.9) | **Met**, but for 100 meshes with shadows, by a hair |
| A 3D scene built | 16.7 | 19.7 to 36.6 (23.5 to 49.2) | **Missed** |
| 3D in a 1080p comp: plain, lit, sorted by depth | 33.3 | 6.9 (10.5), 19.1 (23.9), 27.5 (28.4) | **Met** |
| The same at 4K | 33.3 | 32.8 (38.4), 78, 107 | The plain one's rate holds; **missed** |
| A 24 MP photo, twelve ops, full and half | 16.7 | 122 (126), 35 (54) | **Missed** |

Opening the GPU takes 13 to 80 ms there and every kernel compiles in 0.7 s. In a 3D scene and a
panned page each kernel takes about 4.3 times an RTX 5060's time, near what the hardware is worth: no
kernel found yet that suits Metal badly. 72 % of 3D's time is shading every sample (P9), 70 % of a
panned page's is drawing paths: half of that the edges, strokes and fills alike. Tried there and
worth nothing: one square root a path instead of one a segment, and leaving a path before its
header is read.

1. Each session is a script. It reports time a frame, peak memory and every node
   that ran on the CPU.
2. What misses is fixed, in the order below, and timed again. None is started before
   a number asks for it (D14, D22).
3. **No overdraw** (the owner, 2027-01-01): work is done only where there is paint, and
   never under what hides it. Every node that can says where its picture is clear
   (`Op::ink`), and a test counts the pixels made for a small shape on a large page,
   so it does not come back.

#### Fixes the timings ask for

The order (the owner, 2027-01-01): each row below on the exact path, timed before and
after, until the table above is met; then a fast path where one is still needed (D47);
then, last of the speed work, rows 4 and 5:

- **The readback tax** (built, 2027-01-01): a whole PDF page of 56 MB came back in about 32 ms and
  now in 13, a RAW's picture in 18 and now in 8: kept landing buffers, a copy on the caller's threads.
  Then the picture made into bytes on the card (`EncodeFrame`): 50 paths dragged come back in 7.1 ms
  where their floats took 14, one 4K clip's frame in 22 where they took 34. What is left is
  the cable, by size. A host that draws in the same window takes a `GpuTexture` and pays none of it.
- **The cold start:** opening the GPU, the first frame after it, and a file's first
  picture, each on its own, with and without a warm driver cache; then less of it.

Then [what is still missing](#what-is-still-missing).

*Taken from how others do it* (Skia's Graphite, Vello, Impeller, read 2027-01-01), each
the same picture, each only for a row above that is still missed:

- **Draw nothing that is covered** (Graphite's depth test). Built: a layer wholly under an opaque
  one is not made, and in a run of layers each tile begins at the last picture that covers it.
  Left: an opaque *shape* that fills a tile, and a picture that was moved.
- **One pass for many shapes** (Vello). Built: a run of paths is filed by tile and drawn by one
  dispatch.
- **Work only at the edges** (Vello's sparse strips). Built inside one path: a cell with no edge
  costs no edge. **Tried and not built:** filing a path only under the tiles it draws in, and as
  a fill where it covers one whole (2027-01-01). The pictures had the same bits, the card was no
  faster (843 µs a pass, then 853) and the processor slower.
- **From GPUI and Rune** (read 2027-01-01). Both draw a box, a rounded corner and a shadow by a
  formula each, and a letter from a picture of it kept in a shared sheet; PIXL sends each as a
  path. Worth a try for pages: a letter's coverage kept while a page moves by whole pixels, the
  same picture; a box by its own formula. Rune measured its frames and found the time in making
  again what had not changed: of a page here, two thirds is the processor's too, so what
  a view that only moved last planned is kept first. GPUI draws its whole window again each
  frame, and Iced cuts shapes into triangles: neither is taken.
- **The output made on the device.** Built: `EncodeFrame` has a kernel, in every layout. Left:
  an HDR signal, whose light level is measured on the CPU. **The grade's chain split** is built too
  (the cold start, below).
- **3D** (three.js, Bevy, Unreal's Nanite): a mesh outside the view is dropped by its box
  before its points are touched (being built). Then the camera alone is sent: today the
  processor projects every triangle again for a move, in f64, and uploads it. On the
  card the points would stand and one matrix change, but in f32, so an edge can fall on
  the other side of a sample: parity decides whether it is the exact path or a fast one
  (D47). Then what is hidden behind what is already drawn in a tile, skipped by depth.
  Small triangles drawn by compute, as Nanite does, are there already.
- **Left of 3D on the card's triangle hardware** (built: it asks the exact edge test at
  every sample): shadow maps and `SceneDepth` still have the processor place and sort every
  triangle; so do meshes that are see-through, cut out, or cross the near or far plane.
- **Left of pictures made on the device** (built for `RasterImage`, `PixelSource`, `Still`): one
  with an ICC profile is still read on the processor. It is sent once and resized on the
  device at each zoom (built); reading it there is left.
- **Left of Denoise's estimate** (built: a few numbers come back, not the picture): it is not
  kept for a grade with a mask input, and with two Denoises a change to one measures both.
- **Reflections** (built: a better tree, the nearer box first; the kernel 507 ms to 288 on average): at eight
  rays a sample and 1080p a frame still takes 0.4 s without a cache, much of it the tree, built on
  one thread of the processor each time the scene changes. Left: build it on the caller's threads, and
  move it when a mesh only moves.
- **Several layers blending in one ICC profile** each build that profile once a frame.
- **The cold start, as built** (2027-01-01, RTX 5060, the driver's cache empty): opening the GPU takes
  0.2 s, no longer 14, and compiles nothing. A render queues its work, then compiles the kernels that
  are missing together, on the caller's threads; a grade's are a chain of just the operations it
  has, until `prepare` has made the one of them all; layers that only lie Normal are drawn by a build
  without the blend formulas. The first picture takes 0.3 s (a drawing, text, sprites), 0.56 (a page),
  0.7 to 0.9 (a photo, a graded video, a comp, 3D, a brush); a photo took 4.3 and a brush 5.4. The
  first blended layer of a session that has not called `prepare` waits up to 0.6 s for the other
  build. Left: the scene's kernel (0.7); a pipeline cache whose bytes the host keeps, for a
  driver that keeps none (`wgpu` has one on Vulkan only; Metal needs its own way).
- **The last plan is kept** (asked for by the owner, 2027-01-01; built that day). The cache holds what the last render
  found of each node: its edges' places, its facts and its keys. A node that is the same object,
  reading what it read at the same time and scale, is taken from there; one thing out of its place and
  the whole plan is made anew (`plan.rs`, `Trail`). A caller states nothing. Dragging one shape of
  1,000 (3,003 nodes) takes a seventh less; where everything moves (a zoom, sprites) it gains nothing
  and costs under 2%. With it the plan lost its lists a node, its keys their padding, and threads
  their start for outlines already made: a page zoomed 11.2 ms to 9.2, 1,000 shapes dragged 9.6 to 7.1
  before the kept plan. Left, each under 5%: the order, where each picture can mark and the
  rectangles are still worked out each frame (1 ms at 3,000 nodes); nothing is taken up when time moves,
  so a played comp plans each frame.

Measured 2026-12-31 on an i7-14700F and an RTX 5060, median on the GPU. The list
grows until every session has run; the order is set then. A cause is a fact only
where it says "known".

| # | What is slow | Measured | Cause | Fix |
|---|---|---|---|---|
| 1 | Many small layers over a big picture (`game_2d`) | 100 sprites 50 ms, 1,000 sprites 674 ms | Known: each `Composite` makes the whole frame again for a 64 px sprite | Composite only where the layer is; many layers in one pass |
| 2 | Vector paths (`vector_live`) | 50 paths 279 ms, 200 paths 2.75 s | Known: the fill itself. 500 paths in one `VectorFill` take 1.2 s at 1080p and 9.2 s at 4K, strokes and a page of text the same way; 1 adds to it. With 1,000 paths the graphics card is 97% busy, the processor idle, and 4.8 GB of graphics memory is held | Profile, then bound each fill to its path and keep what did not change |
| 3 | 3D scenes (`game_3d`) | 1 to 100 meshes 86–100 ms; with shadows 138–152 ms. The CPU takes 64–69 ms without shadows | Not known: a cost for each frame, not each mesh, and over half of it outside the nodes | Profile first |
| 4 | Reading a finished picture back | 18 ms on a RAW exposure drag, now 8 | Known: new memory on both sides of each copy, one thread | Built: both said above. To pay nothing: [inside another app's window](#inside-another-apps-window) |
| 5 | Opening the GPU | 14 s, now 0.2 s | Known: every kernel was compiled at the start | Built: each when first needed, or ahead with `GpuSession::prepare`; what is left is said above |
| 6 | Vector paths on the CPU | 50 paths 31–53 s a frame | Known to be `VectorFill`; why is not | Profile; it is the oracle, so its values may not move |
| 7 | A brush on a 50-layer document (`brush`) | Does not finish: the 8 GB card is out of memory | Known: too much graphics memory asked for; suspected: a whole-page picture held for each layer | Hold only what the brush's rectangle needs; stay within a stated budget of graphics memory |
| 8 | Video playback (`timeline_4k`) | 426 ms a frame, three 4K tracks, decode apart; the budget is 41 | Known: 370 ms is `FrameSourceRead`, which turns NV12 and P010 into PixlRGB on the CPU | Do it on the GPU, then take the frame without a copy |
| 9 | Three effects at 1080p | Bloom 25 ms, dehaze 27 ms, denoise 66 ms | Not known | Profile |
| 10 | Simulations at 1080p | Particles 53 ms, fluid 483 ms | Not known | Profile |
| 11 | Files, 24 MP, on the CPU | WebP written in 3.3 s, read in 0.5 s; the others 0.1 to 0.4 s | libwebp's own effort, stated by the caller | Time it at other efforts before anything else |
| 12 | Heal and clone brushes | 91 ms and 12.5 ms, more with each spot | Known: every spot is done again each frame | Keep the picture under the spot being moved |
| 13 | A brush over a photo (`smudge`) | 105 ms | Known: the 24 MP source is read again for each new rectangle; the dab is under 2 ms | Read a source once |
| 14 | A live grade of twelve ops (`photo_live`) | 114 ms at 2160x1440, 26 at half | Not known; half of it is outside the nodes | Profile |
| 15 | Graphs of many nodes | Not timed apart yet | Known: every node is written as JSON on each render, changed or not, and hashed for its cache key; a node with a curve is turned to JSON again each frame, and an edit outside the typed core goes there and back | Time it, then keep a node's written form until an edit changes it. No protobuf (the owner, 2027-01-01): JSON stays the one written form |

**Written, not timed yet:** Photoshop's gestures (a mask painted, a layer moved, faded
and reblended, liquify, heal, clone, smudge, type); video scrubbed, played under a
grade and with a decode; a 3D scene built; 3D in a comp; a PDF, an SVG, a PSD and a
page of text.

**No session yet:** a selection by a model, the wait for its mask and the edit through
it; any use held for ten minutes, for heat and memory; the start, from opening the
engine to the first picture; an M2 Pro, then a phone. Processor and graphics load,
graphics memory, power and heat are sampled beside each session, from outside.

Not speed, found on the way: `roster_golden` uses a picture that states no colour and
cannot run; the 30-minute fuzz soak of every target has not been run (15 s each is
clean).

*Not in it:* speed nobody measured.

*Done when* the table has an RTX 5060 and an M2 Pro column, and each budget is
met or its miss is explained.

#### Fast paths, each one stated

Built after the exact paths (D47; the owner, 2027-01-01: build them, for who needs them).
The rules: the caller states each by name and no path is ever taken for it; the report
says which ran; the exact path is unchanged and is what an export uses; a fast picture is
never kept under an exact one's key; each has a stated error, measured against the exact
picture and tested as a bar of its own. What a path gains is **not known until timed**:
one that gains under a fifth is not built.

| # | Where | The exact path now | The fast path | What is given up |
|---|---|---|---|---|
| P1 | Every picture on the GPU | 32-bit float, 16 bytes a pixel | 16-bit float for what is between nodes: half the memory to move, which is what a long photo or 4K chain waits for | About 11 bits a sample: clean at 8 and most 10-bit output; long sums and deep shadows may band. **Tried and not built:** halving the memory gained nothing in layers on an RTX 5060 and 6 % of a frame on an M2 Pro; a photo might gain a quarter at best |
| P2 | Photo, RAW, video while a control moves | The whole chain at the size shown | The chain at half or quarter size, settling to full when the hand stops | Fine detail while dragging; effects with a radius look a little different |
| P3 | Clarity, dehaze, glow, blurs, denoise | Every pixel of every pass | The wide part worked out at a quarter size and laid back along edges | Slight halos at hard edges |
| P4 | Dehaze's light, auto measurements, a tone map's range | Read from every pixel, this frame | From a small picture, or the frame before | A frame late; a slow drift at a cut |
| P5 | Zoom and pan of pages, drawings, text | Redrawn at every step | **Done, and no path of its own:** the last picture left on the device, pinned and stretched (graph.md, "A page that stays smooth"). A PDF or an SVG page takes 0.9 ms a frame on an RTX 5060 where drawing it takes 10 to 12, and 2.3 (5.3) on an M2 Pro where it takes 20 to 24 | Soft while zooming, clear past the picture's edge |
| P6 | Edges of shapes and glyphs | Each pixel's distance to the nearest edge, in 64-bit on the CPU | A few samples a pixel, or a distance field for small text | Edges slightly rougher |
| P7 | Moved layers, sprites | The stated kernel, its taps worked out in our code | **Not to be built:** the card works under 2 ms of a frame of 1,000 sprites; the processor's planning of 3,000 nodes is the rest. Left instead, on the exact path: one node that lays a picture at many places | A little softness, 8-bit weights |
| P8 | 3D: which triangle is at a pixel | Hardware draws each triangle a little large, our code tests each sample's edges and depth | **Built** (`FastPath::HardwareEdges`): the hardware's answer as it is. A frame takes 12 to 26 % less on an RTX 5060 and 8 to 27 % on an M2 Pro, least where the meshes are all around the camera | A hair's width at edges: under 1 pixel in 1,000 off by more than 1/64 |
| P9 | 3D: smooth edges | Every sample shaded | Smoothed from the frames before. **Tried and not built:** a triangle shaded once for four samples (branch `swarm/shade-four`), on the CPU and the GPU alike, gained nothing with 100,000 triangles or 4,000: light is a fifth of the kernel, and with mirrors 32 pixels wait for the slowest of them | Trails on fast motion |
| P10 | 3D: shadows, reflections | Kept maps, traced rays | Lower-size shadows; reflections from what is on screen | Softer shadows; what is off screen is not mirrored |
| P11 | 3D: far and tiny meshes | Every triangle | Simpler meshes by size on screen | Small pops |
| P12 | Depth-sorted comps | Sorted at every sample | Sorted a layer | Layers that cross each other are wrong |
| P13 | Healing | Solved to 1e-11 on the CPU | Solved on the GPU in 32-bit, to what a screen shows | Not the same bits as the export |
| P14 | RAW | The stated demosaic | Half-size from each 2 by 2 cell while dragging | Detail while dragging |
| P15 | Denoise, motion, optical flow | Full search | Fewer frames, a smaller search | More noise left; fast motion torn |
| P16 | Fluids, particles, liquify | 32-bit at the stated grid | A coarser grid, 16-bit | Small swirls |
| P17 | Every frame | Checked for bad numbers | Checked every so many frames | A bad number shows before it is refused |
| P18 | Showing the picture | Waits for this frame | The frame before is shown while this one is made | One frame later to the hand, more frames a second |
| P19 | First use | Every shader before the first picture | The ones asked for, the rest as they come | A hitch the first time a tool is used |
| P20 | The CPU | Same bits at any thread count | Sums shared as they fall, wider SIMD | Last bits differ between machines |

Order: P5 and P8 are done; P1, P7 and P9 were measured and are not built. P2 is a render's
`scale` and meets the bar for photos. Left: P6, P18, P13.

### What is still missing

After [Fast enough](#fast-enough), not before it (the owner, 2026-12-31). What After
Effects, Acrobat and Photoshop have that PIXL does not, read in the code 2026-12-31 and
not tried one by one:

**Built 2027-01-02:** the area of the pixel covered, for every fill and stroke on both
devices; one HDR master for timelines, comps and scenes; 3D in a comp (lights, shadows, models,
extruded text, moving and switched cameras); PDF passwords, layers, annotations, form values, named
character maps and stated fonts; every SVG filter primitive; PSD at 16 and 32 bits, CMYK, Lab,
vector masks, fill opacity, Blend If, knockout, fill layers and layer effects. Left of them:

- **Text:** neither hinting nor colour sub-pixel (LCD) text. Coverage averages the winding before the
  fill rule, so an outline that crosses itself inside one pixel is a little off there.
- **3D edges** are smoothed by 1, 4 or up to 64 samples a pixel, each shaded: good, and dear. No
  cheaper kind is there (P9).
- *HDR master:* no gain-map pair from a graph; over C no call for `measure_light`.
- *PDF:* certificate (public-key) encryption, XFA forms, a layer's `/AS` and `/Configs`,
  `NoRotate`, vertical forms of a stated font's letters.
- *SVG:* `foreignObject` is refused, listed by its name: it holds HTML. A filter under a rotation or
  a shear, an `feImage` of an element, `FillPaint` and `StrokePaint` are listed too; `SvgFilter` has no
  kernel.
- *PSD:* satin, an inner shadow's offset, effects, fill and knockout on a group; text and smart
  objects arrive as pixels. `convert`'s flat decode of a PSD with no merged picture says nothing of
  the vector masks, effects, fill opacity and Blend If it leaves out.
- Nothing writes a PDF, an SVG or a PSD yet (vector export is M4).

- **To build once PIXL has been compared with other engines** (the owner, 2027-01-02), in this order:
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
  - **Not now:** PDFs locked to a certificate (rare outside companies and governments). Refused by name today.
  - **The host's:** HTML inside an SVG (`foreignObject`). A host with a layout engine draws it and hands PIXL the
    picture; the import goes on listing what it skipped, and where.
- *Under a user interface* (the owner, 2027-01-01). To draw an app's interface, and not
  only what is in it:
  - a start in 50 to 100 ms, where opening the GPU takes about 13 s cold (the cold
    start, [above](#fixes-the-timings-ask-for), comes first);
  - drawing straight into the app's surface, and only the part that changed
    ([another app's window](#inside-another-apps-window));
  - small text from a store of drawn glyphs: thousands at 10 to 18 px, scrolled at 120 a
    second. A page of text is drawn from its outlines today. A stored glyph is keyed by
    its place within the pixel, or it is not the same picture;
  - thousands of small rectangles, borders, shadows and labels in one command, not one
    or more for each node;
  - dozens of changes a frame from another language. Over C an edit is JSON; time it
    first, then a typed call for the common ones. No protobuf (the owner, 2027-01-01).

*Done when* each line is built with a test of its values, or refused here with its reason.

### Inside another app's window

**Built 2027-01-02**, on `wgpu` 31: `GpuSession::on_device`, `on_metal` and `on_vulkan`;
`GpuTexture::of_wgpu` and `write_at` with a display's own primaries, alpha premultiplied;
`graph::changed_rect`; over C `pixl_gpu_from_metal`, `pixl_gpu_from_vulkan` and a frame source that says
what its frames are. `examples/window.rs` renders on a device it was handed.

Left: a PQ or HLG display write; over C the display write and the changed rectangle; `on_vulkan` run
against a real host's device (its refusals and Metal's twin are tested, its own path is compiled).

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
   shows a picture without a copy, so [another app's window](#inside-another-apps-window)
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

## Smaller gaps

Real, found, and blocking nothing. Good first contributions; each is one pull
request with its own test.

| Area | Gap |
|---|---|
| Frames | Interlaced 4:2:0 |
| Animation | A Bezier key put where a half would need a handle past its range is refused |
| Time | Equal-power fades of one clip may not overlap |
| Culling | Blur and look-alike measures are tried on made pictures only, not yet on photographs |

Found by the audit of 2027-01-02 and left, each with its reason:

- Optical flow is worked out again for each in-between frame of one pair, and for a stabiliser's whole
  window every frame: it wants a place in the render cache.
- A program of sound remakes every clip when it is compiled again, a stretched one too.
- A graph copied for an edit copies every node's names and edges.
- Pattern tiles and paint tips are decoded each time their node runs.
- The CPU runs a group's graph with no cache; the GPU lays groups out flat.
- A masked group of grades runs over the whole canvas on the GPU; the CPU crops to the mask.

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
| D47 | **What M5 finds slow is fixed for quality and speed together, then timed again.** The exact path is fixed first; only then, where speed would still cost quality, the graph gets a fast path beside it (the owner, 2026-12-31) | The caller states which it wants and the report says which ran: never a silent fallback. The exact path stays the oracle |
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
