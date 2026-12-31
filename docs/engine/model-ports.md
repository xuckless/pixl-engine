# Models: what can plug in, and where

Decisions D31 and D32: PIXL ships no model, trains
none for a release and picks none. A client brings every model, through one of
three ports. This page is the inventory and the contract.

**Status, 2026-12-27.** All three ports are written and tested in Rust. The
bindings do not carry Port A or Port C yet.

## The three ports

Which port a model uses follows from *when it is called* and *who does the
work round it*, never from what the model is.

| Port | Called | The client supplies | PIXL does |
|---|---|---|---|
| **A. Tensors** (`ModelRuntime`) | inside a render | "run these named tensors, give back those" | everything round it: the colour space and curve, tiling and seams, padding, noise conditioning, regions, masks, reports |
| **B. A node** (`PluginOp`, `FrameProvider`, `AudioPlugin`) | inside a render | a whole node: ports, reach, pixels in PixlRGB in and out | the graph round it: planning, regions, caching, threads, checks |
| **C. A maker** (`Maker`) | **between** renders, never in one | an answer to a stated ask | the ask (pictures, masks, words, size, colour), and the answer turned into `Edit`s that add layers under UIDs |

- **A** is for a model of a kind PIXL already knows how to feed.
- **B** is for a model that replaces a node or is a new kind of node.
- **C** is for anything slow, remote, paid or different on every call:
  diffusion and other generative models. Their answers are pinned as ordinary
  layers, so a render stays repeatable, works offline and costs nothing twice.

## Rules every port keeps

1. **Stated, never guessed.** A model says its inputs, outputs, colour space
   and size; a mismatch is refused by field. A feature with no model given is
   refused, not replaced.
2. **An identity.** Every model has an `id` and a `version` the client states.
   Both go into the report and the cache key: a new version is a new result.
3. **Colour is PixlRGB at the graph's edge.** What a model sees is stated
   (`ModelSpace`), never assumed.
4. **Cancel is honoured**, and a cancelled call leaves nothing behind.
5. **Every sample is a number.** What a model answers is checked like any
   node's output.
6. **The engine opens no socket.** A remote model is the client's call.
7. **The CPU oracle does not cover a client's model.** A render that used one
   says so in its report.

## The inventory

"Now" is what runs with no model. "Port" is where a model goes.

### Pictures

| Feature | Now | A model that fits | In → out | Port |
|---|---|---|---|---|
| Demosaic, Bayer and X-Trans | classical, or a model | learned demosaic, joint denoise | mosaic planes (+ noise map) → RGB | A |
| RAW denoise | classical, or a model | mosaic-domain denoiser | packed planes → planes | A |
| Denoise, restore, deblur, de-JPEG | classical denoise, or a model | restoration nets | RGB (+ conditioning) → RGB | A |
| Upscale | kernels, or a model | super-resolution ×2 to ×8 | RGB → RGB × n | A |
| Class masks (sky, skin, hair, subject) | a model only | semantic segmentation, saliency | RGB → planes | A |
| Click and box masks | a model only | promptable segmentation (encoder, decoder) | RGB + points → planes | A |
| Masks from words | a model only | concept segmentation | RGB + text → instances | A |
| Matting (hair, glass) | guided refine | alpha matting | RGB + trimap → alpha | A |
| Depth (lens blur, relight, 2.5D) | a plane the caller gives | monocular depth | RGB → plane | A |
| Remove, fill inside the frame | clone, heal, patch search, or a model | inpainting | RGB + mask → RGB | A |
| Faces and landmarks | a model only | detectors, landmarkers | RGB → points | A |
| Auto-tone, white balance, look match | `analyze` figures | parameter predictors | RGB → `GradeOp`s | C (answers edits, not pixels) |
| Colourise, relight, style | none | image-to-image | RGB → RGB | B when local, C when generative |
| SDR to HDR | `Expand` operators | inverse tone mapping | RGB → RGB with headroom | B |
| Search, tags, captions | none | embeddings, captioning | the host's, beside the engine | none |

### Video

| Feature | Now | A model that fits | In → out | Port |
|---|---|---|---|---|
| Frames between (`Between::Flow`) | block-matched flow | flow, frame interpolation | two frames + time → frame | B |
| Tracking | template tracking | point and mask trackers | frames → curves | C (answers `SetCurve` edits) |
| Rotoscoping | keyers, masks per frame | video segmentation | frames + prompt → a mask per frame | B through `FrameProvider` |
| Video denoise, upscale | per frame | temporal nets | frames → frame | B (states the frames it needs) |
| Stabilise, retime to a beat | curves | predictors | frames, audio → curves | C |

### Audio

| Feature | Now | A model that fits | In → out | Port |
|---|---|---|---|---|
| Live instrument or effect | built-in units | small real-time nets | block → block, no allocation | B (`AudioPlugin`) |
| Speech clean-up, stem separation | EQ, gate | separation nets | sound → sounds | C (one new track per stem) |
| Notes from sound | none | transcription | sound → pattern | C |
| Speech, music and effects from words | none | generative audio | words → sound | C |

### Documents, drawing, 3D

| Feature | Now | A model that fits | In → out | Port |
|---|---|---|---|---|
| Generate, extend, replace a region | none | diffusion and multimodal image models | words + pictures + mask → layers | C |
| Split a flat picture into layers | none | layered decomposition | picture → named layers with alpha | C |
| Text in a picture to live text | none | OCR and font match | picture → text nodes | C |
| Raster to vector | none | tracing nets | picture → paths | C |
| Layout and design from words | `layout` | language models | words → nodes | C, or the agent path |
| A mesh or a scene from pictures | glTF import | image-to-3D | pictures → mesh, maps | C |
| Pose and motion | skins, curves | pose estimators, motion models | frames or words → curves | C |

## Port A: `ModelRuntime`

`src/ai/port.rs`. A client implements the trait, makes a session of it, names
it in the request and hands the session over beside it:

```rust
pub trait ModelRuntime: Send + Sync {
    /// Its tensors by name, element and shape (a free dimension is `None`),
    /// and what the model states about itself (`pixl.model_space`, ...).
    fn describe(&self) -> &ModelDescription;
    /// The declared inputs in, every declared output back. One call at a time
    /// for a session. Look at `cancel` between steps.
    fn run(&self, inputs: Vec<Tensor<'_>>, cancel: &CancelToken) -> Result<Vec<Tensor<'static>>, PixlError>;
}

let session = ModelSession::client("my-denoiser", "3", Arc::new(MyRuntime))?;
let request = ConvertRequest {
    enhance: Some(vec![EnhanceStep::Model(EnhancerRef {
        model: ModelRef::Client { id: "my-denoiser".into(), version: "3".into() },
        ..step
    })]),
    sessions: vec![session],
    ..request
};
```

- **A tensor** is `Tensor { name, shape, data }`, `data` one of `F32`, `F16`,
  `I64`, `I32`, `U8`, `Bool`, row-major. An input may borrow PIXL's own samples
  (an embedding's 16 MB is not copied for a click); an answer owns its own.
- **`ModelRef`** is `Onnx(OnnxModel { model_path, runtime_library, provider,
  session })` or `Client { id, version }`: plain JSON either way. A `Client`
  model whose session is not in `sessions` (or `Resources::model_sessions`) is
  refused by the field that names it.
- **Which features:** upscale, the enhance chain, RAW denoise, demosaic, class,
  prompt and concept segmentation, inpainting, faces with landmarks and
  blendshapes, and `benchmark`, in every build. ONNX Runtime is one
  implementation behind the same seam (`src/ai/onnx.rs`, feature `enhance`, the
  only code the feature holds); a build without it answers `NotImplemented` to an
  `Onnx` model, naming its field.
- **An answer is untrusted.** Every declared output, once, of the declared
  element and a shape that fits it, as many samples as the shape says, every one
  a number. Anything else is `Model { stage: "run" }` naming the model and the
  tensor. (An ONNX image model's non-finite samples stay counted in
  `non_finite`, as they were.)
- **A cancel** during the run gives `Cancelled`, whatever the runtime answered.
- **Identity.** The id and version stand where an ONNX file's name, provider and
  digest do: `ModelRan` in every report, `ModelIdentity` in an embedding's
  provenance and a decoder's `encoder`, and the `ModelRef` in a node's payload,
  which the render cache's key covers. A changed model needs a new version.
- **What the model states** (`ModelDescription::metadata`) is held to the request
  as an ONNX graph's metadata is: `pixl.model_space`, `pixl.mosaic_encoding`,
  `pixl.mosaic_noise`.
- The C, Apple and Android bindings cannot make a client session yet: a
  runtime is a Rust object.

Held by `tests/model_runtime.rs`: every feature on a runtime of arithmetic, with
no download and no feature. A whole program:
[`examples/port_model.rs`](../../examples/port_model.rs), a brightness threshold
driving class segmentation.

## Port B: a node

Exists: `Resources::plugins` (`PluginOp` builds an `Op`), `frame_sources`
(`FrameProvider`) and the audio runtime's `AudioPlugin`
([plugins.md](plugins.md), [audio.md](audio.md)). An `Op` states its reach and
frames like any node, so regions and caching hold. It runs on the CPU. Whole
programs: [`examples/port_effect.rs`](../../examples/port_effect.rs) (a plug-in)
and [`examples/port_decoder.rs`](../../examples/port_decoder.rs) (a frame
source).

## Port C: `Maker`

Written: `src/maker.rs`, public as `pixl_engine::maker`.

```rust
pub trait Maker: Send + Sync {
    fn id(&self) -> &str;
    fn version(&self) -> &str;
    fn accepts(&self, ask: &Ask) -> Result<(), PixlError>;
    fn make(&self, ask: &Ask, cancel: &CancelToken) -> Result<Vec<Part>, PixlError>;
}

let answer = maker::make(&my_maker, &ask, &cancel)?;          // checked, with its Provenance
let placed = maker::place(&answer, &graph, &over, namespace)?; // edits, not applied
let (graph, undo) = apply_edits(&graph, &placed.edits)?;
placed.supply(&mut resources);                                 // what the new nodes read
```

- An **`Ask`** states a `Task` (`Picture`, `Video`, `Sound`, `Edits`) with its
  size, length or rate and whether one part or layers are wanted; words with
  their role; references (pictures, video, sound) with theirs; a seed; and the
  client's own settings, which PIXL never reads. Filling a region is a picture
  ask with a `Source` and a `Mask` reference.
- A **`Part`** is a named layer, bottom first: a picture or a video with its
  place, size, blend and opacity, a sound with its gain, or `Edits`. Curves,
  notes, paths, text and meshes come back as `Edits`, since each is nodes and
  parameters already.
- **`place`** lays the parts over the nodes `Over` names. Whatever read those
  nodes, an edge or an output, reads the top part instead. Undo is
  `apply_edits`' inverse.
- **`Provenance`** (the maker's id and version, the words, the seed, the
  settings) comes back beside the edits. The host stores it: a graph node has
  no place for it.
- A client whose model answers later skips the trait, builds the `Answer` and
  calls `place`.
- An answer of the wrong kind or count is refused as `Model { stage: "make" }`,
  a part that cannot be placed by field (`parts[2].cover.opacity`).
- A whole program, from the ask to an edited render:
  [`examples/port_maker.rs`](../../examples/port_maker.rs).

## What this frees PIXL from

- No model is trained, exported, hosted or licensed for a release. The roster (`tests/models/roster.json`) is an example of clients' choices, outside the engine.
- Tests use small authored models and a runtime written in the test, so no
  suite needs a download.
