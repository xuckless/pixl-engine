# The bindings

**PIXL supplies C.** `bindings/c` (the crate `pixl-c`) is the one interface for
every language but Rust. `bindings/host` (the crate `pixl-host`) holds every
engine call by name; C only carries JSON and objects across.

Each release has the library for Mac, Windows, Linux, iPhone, iPad and Android
([shipping.md](shipping.md)); the web follows. `bindings/apple` (Swift) and
`bindings/android` (Kotlin) are starts on wrappers over it, not supplied yet, and so
is `bindings/node` (below). Nothing has run on an iPhone, iPad or Android device yet.

## A call

A call is a name, a JSON request and objects.

- **The request** is the engine's own type in its serde form: externally tagged
  enums, snake_case fields. Every field is stated; an unknown one is refused by
  `request`, at any depth. A field that may be absent in Rust is `null` here.
- **The objects** are what is not JSON: files, samples, graphs, fonts, models, a
  GPU session, a cache. Each crosses beside the request under a name. A name
  the call does not take, or an object of the wrong kind, is refused by that
  name.
- **The reply** is a JSON report and objects under names the next call takes. An
  import answers `graph`, `stills/<key>`, `fonts/<key>` and `meshes/<key>`,
  which are the names a `render` reads, so its objects are passed on as they
  are. Where the report mentions an object it holds the object's name.

An error is `{code, message, detail}`: the `PixlError` variant's name, its text,
and the variant itself (`detail.InvalidRequest.field`).

A `source` may be a path in the request or bytes attached as `source`; giving
both is refused. Bytes elsewhere in a request (`RasterRef::PngBytes`, an ICC
profile) cross as arrays of numbers: name a file instead.

## The ABI

`bindings/c/include/pixl.h` states every function's contract and numbers the ABI:
`PIXL_ABI_VERSION`, which `pixl_abi_version` answers for the linked library
(`pixl_version` answers its release). Within 0.x a removal or a change raises the
number; from 1.0 nothing is removed or changed. An addition raises nothing, nor
does growth at the end of a struct that starts with `size`. `pixl_frame_source`
takes the struct with or without `described`, and a later growth keeps both.
A source that sets `described` is asked what its frames are
(`FrameProvider::describes`) by the planes' descriptors alone.

Two committed files describe it, and wrappers in other languages are generated
from them:

- `bindings/c/pixl.abi.json`: functions, structs with offsets and sizes on a
  64-bit target, enums and macros. `bindings/c/abi.py` writes it from the header,
  with `tests/abi.c`, and states its shape.
- `bindings/c/pixl.calls.json`: the calls, with the object names each takes and
  makes, as the `calls` example of `pixl-host` prints them.

To change the interface:

```sh
cargo run -p pixl-host --example calls > /tmp/calls.json
python3 bindings/c/abi.py --calls /tmp/calls.json
```

`abi.py` refuses a breaking change while the number stands. CI runs
`abi.py --self-test` and `--check` (the header, `src/lib.rs` and the files agree),
and `tests/run.sh` compares the calls and compiles the layout.

## The calls

Names in brackets are optional. `resources` stands for `stills/<key>`,
`pixels/<key>`, `files/<key>`, `audio_sources/<key>`, `fonts/<key>`,
`meshes/<key>`, `models/<any>` and `gpu_frames/<key>`.

| Call | Request | Objects taken | Objects made |
|---|---|---|---|
| `probe` | `source` | [`source`] | |
| `convert` | `ConvertRequest` | [`source`, `models/`, `cancel`] | `file` for `Sink::Bytes`, the render's outputs |
| `transcode` | `ConvertRequest` | [`source`, `cancel`] | `file` for `Sink::Bytes` |
| `suggest_encode` | `info`, `threads` | | |
| `read_camera_profile` | nothing | `bytes` | |
| `dng_lens_correction` | `info`, `raw` | | |
| `lens_frame` | `lens`, `width`, `height`, `threads`, `limits` | | |
| `framing_crop` | `framing`, `width`, `height` | | |
| `upright_from_lines` | `lines`, `width`, `height`, `focal` | | |
| `white_balance_from_pixel` | `rgb`, `space` | | |
| `timecode` | `at`, `rate`, `drop` | | the label |
| `read_timecode` | `text`, `rate` | | the `Time` |
| `edit_curve` | `curve`, `edit` (a `CurveEdit`) | | the `Curve` |
| `graph` | `graph` | | `graph` |
| `graph_json` | nothing | `graph` | |
| `node_ports` | `kind` (a `NodeKind`) | | its ports (`name`, `type`, `arity`) and `output`; a plug-in is refused |
| `apply_edits` | `edits` | `graph` | `graph`; the report holds `undo` |
| `render` | below | `graph`, [resources, `textures/<output>`, `gpu`, `pool`, `cache`, `cancel`] | below |
| `parity` | `render`'s | `graph`, `gpu`, [resources, `pool`, `cancel`] | |
| `extent` | `node`, `at` | `graph`, [resources] | |
| `hit_test_bounds` | `layers`, `at`, `x`, `y` | `graph`, [resources] | |
| `hit_test_exact` | those, `threads`, `limits` | `graph`, [resources, `cancel`] | |
| `snap_candidates` | `layers`, `at`, `canvas` | `graph`, [resources] | |
| `snap_point` | `lines`, `point`, `tolerance_px` | | |
| `layout`, `layout_edits` | `root`, `canvas`, `at`, `run` | `graph`, [resources] | |
| `expand_canvas_edits` | `canvas`, `margins` | `graph` | |
| `token_edits` | `tokens`, `mode`, `bindings` | `graph` | |
| `token_usage` | `tokens`, `modes`, `bindings`, `token` | `graph` | |
| `aspect_margins` | `canvas`, `ratio`, `align` (two of `Start`, `Centre`, `End`) | | |
| `network_edits` | `nodes`, `change` (a `NetworkChange`) | `graph` | |
| `instantiate_component` | `output`, `overrides` | `graph` | |
| `reset_overrides` | `overrides`, `scope` | | |
| `push_overrides_to_main` | `overrides` | `graph` | `graph` |
| `detach_instance` | `instance` | `graph` | |
| `graph_from_convert` | `request` (a `ConvertRequest`), `namespace` | [`source`, `models/`] | `graph`, `files/`, `stills/`; the report holds `outputs`, `roi` (what `render` is given) and `graded`, the node whose picture the grade ends with |
| `graph_from_document` | `document`, `namespace`, `limits` | | `graph` |
| `graph_from_comp` | `comp`, `library`, `namespace`, `options` | | `graph` |
| `graph_from_timeline` | `timeline`, `namespace`, `audio` | | `graph` |
| `export_manifest` | `timeline`, `from`, `to`, `bytes_per_frame` | | |
| `graph_from_psd` | `colour`, `blend_space`, `namespace`, `limits` | `file` | `graph`, `stills/` |
| `graph_from_gif` | `colour`, `zero_delay`, `namespace`, `limits` | `file` | `graph`, `stills/` |
| `graph_from_tiff`, `graph_from_eps` | `colour`, `namespace`, `limits` | `file` | `graph`, `stills/` |
| `graph_from_pdf`, `graph_from_ai` | `import`, `namespace` | [`source`, `cancel`] | `pages/<i>/graph`, `stills/`, `fonts/` |
| `graph_from_svg` | `import`, `namespace` | [`source`, `cancel`] | `graph` |
| `graph_from_lottie` | `import`, `namespace` | [`source`, `cancel`] | `graph`, `stills/` |
| `graph_from_gltf` | `container`, `canvas`, `animation`, `namespace`, `limits` | `file`, [`external/<uri>`] | `graph`, `stills/`, `meshes/` |
| `export_lottie` | `LottieExportRequest` | [`cancel`] | |
| `still` | `width`, `height`, `channels`, `depth`, `cicp` | `samples`, [`icc`] | `still` |
| `pixels` | `width`, `height`, `channels`, `samples` (`U8`, `U16`, `F16`, `F32`) | `samples` | `pixels` |
| `font` | `format` (`OpenType`, `{Woff: {max_bytes}}`, `{Woff2: {max_bytes}}`), `index` | `file` | `font` |
| `cancel` | nothing | | `cancel` |
| `pool` | `workers` | | `pool` |
| `cache` | `budget_bytes` | | `cache` |
| `cache_used`, `cache_clear` | nothing | `cache` | |
| `cache_pin` | `node` | `cache`, `value` (a kept output) | |
| `cache_unpin` | `node` | `cache` | |
| `gpu` | `spec` | [`compiled`: bytes `gpu_compiled` answered] | `gpu` |
| `gpu_compiled` | nothing | `gpu` | `compiled` (bytes; none on Metal) |
| `gpu_prepare` | `threads` | `gpu`, [`pool`] | |
| `gpu_frame` | `spec` | `gpu`, `samples` | `frame` |
| `texture_frame` | nothing | `texture` | `frame` |
| `model` | `model` | [`cancel`] | `model` |
| `embedding` | nothing | `bytes` | `embedding` |
| `embedding_bytes` | nothing | `embedding` | `bytes` |
| `segment_prompt` | `PromptSegmentRequest` | `embedding`, [`mask_input` (an earlier answer's logits), `models/`, `cancel`] | `planes/<i>/png`, `planes/<i>/logits` |
| `segment_concept` | `ConceptSegmentRequest` | `embedding`, [`models/`, `cancel`] | `instances/<i>/png` |
| `benchmark` | `BenchmarkRequest` | [`cancel`] | |
| `stroke_begin` | `brush`, `softness`, `flow`, `device` (`Cpu` or `Gpu`), `threads`, `limits` | [`backdrop`, `mask`: kept outputs, `pool`, `gpu`] | `stroke` |
| `stroke_stamp` | `dabs`, `pens`, `threads` | `stroke`, [`pool`, `cancel`] | `image/rgb`, `image/alpha` |
| `stroke_image` | `rect`, `threads` | `stroke`, [`pool`] | the same |
| `stroke_finish` | nothing | `stroke` | |
| `sound` | `rate`, `channels`, `start` | `samples` (floats) | `sound` |
| `sound_samples` | nothing | `sound` | `samples` |
| `sound_from_pcm` | `format`, `rate`, `channels`, `start` | `samples` (bytes) | `sound` |
| `pcm_from_sound` | `format`, `dither` | `sound` | `samples` (bytes) |
| `frame_planes` | `layout`, `width`, `height` | nothing | nothing: where `EncodeFrame` puts each plane |
| `read_flac` | `range`, `max_samples` | `file` | `sound` |
| `write_flac` | `settings` | `sound` | `file` |
| `compile_audio` | `output`, `tempo`, `config` | `graph`, [`audio_sources/<key>`, `cancel`] | `program` |
| `bounce` | `from`, `frames` | `program` (used up), [`cancel`] | `sound` |

A measurement or an analysis is a node, and its report an output of a `render`.

### Compiled kernels

`gpu_compiled` answers what the session has compiled; the host keeps the bytes
and hands them back to `gpu` as `compiled` on a later launch, whose reply says
in `compiled_used` whether they were taken (graph.md, "Compiled kernels the host
keeps"). The bytes must be what `gpu_compiled` answered, unchanged: the driver
takes them as compiled code, and this is the caller's promise.

### A device the host owns

`pixl_gpu_from_metal` (Apple) and `pixl_gpu_from_vulkan` (elsewhere) make the
`gpu` object from the host's own handles rather than from `gpu`'s spec; the
header states what the host promises for as long as that object, and anything
made on it, lives. A picture drawn into a `textures/<name>` there is the
working space's samples, whole: the display write and `changed_rect` are Rust's
only.

### `render`

`{outputs, keep, at, span, roi, scale, placement, threads, limits}`, as the
engine's `RenderRequest`, with three differences:

- `threads` is `{Scoped: n}`, or `Pool` for the attached `pool`.
- `placement` is `Cpu`, or `{Gpu: {fast, device_outputs}}` or `{PerNode: {fast,
  device_outputs, cpu_nodes}}` on the attached `gpu`; `fast` is a list of fast
  paths (graph.md, "Fast paths"), empty for the exact picture, and
  `device_outputs` names those of `keep` that stay on the `gpu`: for
  `cache_pin`, where the samples would only go back up.
- An output's samples come back as objects: `outputs/<name>/rgb` and
  `outputs/<name>/alpha` for a picture, `/data` for a plane, `/sound`,
  `/bytes`, `/pxpl` for ink plates. A measurement is JSON in the report, its
  planes' PNGs objects (`outputs/<name>/planes/<i>/png`). An output named in
  `keep` comes back whole at `outputs/<name>`, unread: for `cache_pin`, or as
  a stroke's `backdrop` or `mask`. A scene, a camera, glyphs, a mosaic and a
  deep picture can only be kept.
- An output with a texture attached as `textures/<name>` is drawn into it and
  never read back; the report's `textures` holds its rectangle.

## What differs by platform

On iPhone and iPad a HEIC or an AVIF is decoded by Apple's ImageIO. Everywhere else
the app decodes it with the system's own decoder and passes the pixels: the file
itself is refused as `Unsupported`. An `Avif` encoding is refused as
`EncoderUnavailable` ([formats.md](formats.md)). A build with the `libheif` feature
does both itself, and the `DecodeFile` node's line in a render's report says which
decoder ran.

## Threads

- A call runs to its end on the thread that makes it.
- A stroke and a program serve one call at a time. A second one that comes
  meanwhile is refused by `stroke` or `program`, never queued: await each.
- Every other object can be used by any number of calls at once.
- Closing an object lets go of the caller's hold; a call that has it finishes.

## Playing sound

A `program` goes to a player that makes blocks.

- `pixl_player_process` allocates nothing, takes no lock and waits
  for nothing, so an `AVAudioSourceNode`'s render block may call it. The host
  brings a new program to that thread and takes the old one off it
  (`pixl_player_swap` or `pixl_player_swap_equal_power`,
  `pixl_player_retired`), as `docs/engine/audio.md` says
  of the `Runtime`. An AAudio callback on Android calls the same functions.

A live event is refused when its value is out of its kind's range: a `NoteOn`
velocity above 0 and at most 1, a finite bend:
`pixl_player_process` answers `false` with a silent block.

## Node

`bindings/node` wraps `pixl.h` for Node 22 or later, on Linux and macOS. It is
**not published** (`private`, no npm dependencies): it is built from a checkout,
against a built library.

```sh
cargo build --profile ci -p pixl-c --features vendored
node bindings/node/build.mjs target/ci/libpixl.so   # --include <Node's headers>
(cd bindings/node && node --expose-gc --test)
node bindings/node/generate.mjs --check             # generated.js against pixl.abi.json
```

- `call(name, request, objects, {signal})` runs on a thread of Node's pool and
  rejects with a `PixlError` (`code`, `message`, `detail`, `field`);
  `callSync` runs on the calling thread. An aborted `signal` cancels a call that
  takes a `cancel` object; any other runs to its end.
- Objects are opaque handles, freed by the garbage collector. Bytes and floats
  are copied both ways (`object`, `data`).
- A frame source's decoder is a JavaScript function that answers at once. The
  engine asks from its own threads and waits for Node's, so `callSync` refuses
  a frame source (by `frame_sources`) and, while a `call` that holds one is
  pending, any call with objects (by `call`).
- `Player` is used by the thread that made it. Node has no audio thread: it
  fills the caller's `Float32Array`.

## What does not cross

- **Host callbacks from a render**, but one: `Resources::plugins` and audio
  plug-ins do not cross to C; a graph that names a plug-in is refused by its
  node. A frame source crosses to C (`pixl_frame_source`), which the engine
  calls from its own threads.
- **`network_to_nodes`** and the lowering's builders, which take a Rust builder.
- **Android's `AHardwareBuffer`**: PIXL has no import of it.
- **Types.** `types.d.ts` is loose; `engine.schema.json` is the full shape.
