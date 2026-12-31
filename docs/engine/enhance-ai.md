# Enhance, JPEG reconstruction and the models

Moved word for word out of CLAUDE.md on 2026-10-05 (the index is [CLAUDE.md](../../CLAUDE.md)). Item numbers ("item 33") refer to [pitfalls.md](pitfalls.md).

## Enhance: better pixels before the grade

`ConvertRequest::enhance: Option<Vec<EnhanceStep>>` lowers onto the graph just
after the source node, before `LensCorrection`, the grade, framing and the
resize ([graph.md](graph.md#the-convert-pipeline-nodespipeline-lowerconvertrs)).
If the first step is `JpegReconstruct` it is the source node `JpegReconstruct`
(a source, not part of `Enhance`); the remaining `Model(EnhancerRef)` (×1:
denoise, deblur, artifact removal) and `Upscale(UpscalerRef)` (×s, Lightroom's
Super Resolution; `then` must be `None`) steps form the `Enhance` node
(`Enhance { steps }`). The node takes a graph image (linear PixlRGB) and returns
a graph image; a step is shown its `ModelSpace`, never rounded between steps,
and the sink rounds once at the output depth. `Resampler::Ai`/`upscaler` are refused by the lowering (an AI
upscale is an `EnhanceStep::Upscale`), and an empty list, the bitstream copies
and RAW → DNG are refused. `ModelSpace::PixlRgb` handles unbounded frames and
PQ/HLG headroom as below.

The model steps run in `src/enhance/mod.rs` (`run_models`), called by the
`Enhance` node; the `Enhance` node's reach is `Reach::Whole` (a region makes
the whole chain and the plan cuts its output):
- Each step names its `ModelSpace`; the graph image is linear PixlRGB, so a
  step is shown linear PixlRGB or sRGB as it asks (`cms::move_f32`, `f32`,
  relative + BPC, grey ↔ RGB), never rounded between steps. Grey frames are
  shown as three equal channels and averaged back.
- A model's answer is exactly `scale ×` its tile each way, or it is refused by
  `enhance[i].scale` (`enhance[i]` at ×1): a count that matches is not enough.
- In: clipped into `0..=1` and counted (`input_clipped`); out: clamped and
  counted (`output_clamped`); a `Model` step blends `x + strength·(model(x) −
  x)` against the unclipped input.
- **Under `ModelSpace::PixlRgb`** (Pass 137; below) the step is shown the
  linear frame through its stated curve: in, a sample past the peak is
  clamped to it and counted and a NaN shown as 0 and counted
  (`input_clipped`); out, an answer past `−1..=1` is clamped and counted
  (`output_clamped`, a NaN as 0, `non_finite`); the blend at `strength < 1`
  is made in the curve's domain against the encoded input, then the curve is
  undone. A `MeasuredNoise` conditioning is refused there
  (`enhance[i].conditioning[j].value`: the estimator reads an encoded
  picture's noise), and so is an `Upscale` step (`enhance[i].model_space`).
- **An unbounded frame** — a `RawMode::Scene` develop (Pass 137) or, from
  0.21.0, a float file (a 32-bit float TIFF, EXR, JPEG XL …; E70) — enters
  the graph as linear PixlRGB with headroom (`ColourState::headroom_nits`)
  and goes through the chain when every step is a `Model` step in `PixlRgb`,
  with what lies above white and below black kept as far as each curve's
  peak; the graph image stays linear PixlRGB and into `Depth::F32` nothing
  rounds, so a float output keeps it above 1. A float file enters linear
  PixlRGB through its profile, or the assigned space, relative colorimetric
  with BPC, so the chain keeps above white what the conversion without it
  keeps: a matrix/shaper profile with parametric curves carries everything
  above 1; a profile whose curves are tables, or a LUT profile, Little CMS
  holds to its range, with or without the chain. Any other step is refused by
  its own field: `enhance[i].model_space` for a `Model` step in an encoded
  space, `enhance[i]` for an `Upscale` or `JpegReconstruct` step; an image
  with headroom before a non-`PixlRgb` step is refused too. The `Enhance`
  node's `Reach::Whole` means a region is the full render cut as on a Scene
  develop.
- **A PQ/HLG source through the chain stays HDR (F7, decision 46; 0.22.0).**
  Under `Preserve` or an `Assign` to `Rec2100Pq`/`Rec2100Hlg`, with `hdr`,
  a chain whose every step is a `Model` step shown `ModelSpace::PixlRgb`
  runs on it: the source node moves the signal into linear PixlRGB through
  its transfer, divided by the graph's fixed white — 1.0 is 203 cd/m²
  (BT.2408, docs/engine/graph.md), and any other `hdr` white is refused by
  `hdr.reference_white_nits` — so highlights sit above 1.0; the curve holds
  what lies past its peak there and counts it (`input_clipped`). The chain hands the graph image on
  in linear PixlRGB with its headroom (`ColourState::headroom_nits`, as an
  applied gain map is), and the sink's `hdr` peak and limit write it out as
  the plain HDR conversion does. `hdr` counts as used by the chain's model
  steps (`validate_hdr`). Refused, by field, on a PQ/HLG chain: a step that
  is not a PixlRgb `Model` step (`enhance[i].model_space`, or `enhance[i]` for
  an upscaler or a reconstruction); `hdr` left out (`hdr`); a `ToneMap`,
  `Expand` or `ConvertTo` policy (`Unsupported "enhance of an hdr source"`:
  tone map in one conversion and enhance the SDR picture in a second). Tests:
  `tests/ai_encoding.rs` `a_pq_source_through_a_pixlrgb_step_stays_hdr`
  (the PQ fixture at the graph's 203 cd/m² white: the identity hands every
  sample back within 2e-3 of itself, nothing counted; any other white
  refused by `hdr.reference_white_nits`; the same bytes at 1 and 4
  threads) and `every_hdr_chain_refusal_names_its_field`.
  Tests: `tests/ai_encoding.rs` (`…_float_file_…`, among them
  `a_region_of_a_float_file_step_is_the_full_render_cut`, and
  `a_scene_frame_through_a_float_tiff_is_the_scene_step`); the identity
  round trip's and the TIFF comparison's tolerances (2e-5, 2e-4) are
  estimates until the end run prints the worst figures.
- **Conditioning**: `Conditioning::Channel` (a constant plane after the colour
  channels, DRUNet's σ map) or `::Tensor { name }` (FFDNet's σ), each
  `ConditionValue::Stated` in the model's units or `MeasuredNoise { gain }` =
  gain × the kernel estimator's σ̂ on the BT.709 luma of the whole frame as the
  model sees it, once, before tiling. The graph check requires every non-image
  input to be named and the channel axis to be 3 + planes
  (`enhance[i].conditioning`).
- Alpha: untouched by a `Model` step; an `Upscale` step enlarges it as `alpha`
  says. Sessions are dropped after each step.
- Refused by name: an ONNX model step without `enhance` (`NotImplemented`), a
  different `runtime_library` from an earlier step
  (`enhance[i].model.runtime_library`), strength outside `(0, 1]`, `then` on a
  chain upscale, a ×s model as a `Model` step (`enhance[i]`), a PQ/HLG source
  outside F7's case above (by the field, or `Unsupported "enhance of an hdr
  source"` under a policy that leaves HDR), and `Resampler::Ai`.
- The `Enhance` node's `NodeReport.detail` carries a `ModelStepReport` per
  model step (`model: ModelRan`, space, tiles, timings, clips,
  strength, conditioning). A model step estimates detail beyond what the file
  holds; the graph report has no `LossReport.synthesised` flag.

**A region with a chain** (Pass 15) is the full render cut, byte for byte: the
chain runs as the `Enhance` node with `Reach::Whole` (it makes the whole
output and the graph cuts the asked rectangle), so every window of every
step runs and `tiles` and the clip counts report the whole run's counts.
Held (`tests/ai.rs`, `tests/jpeg_reconstruct.rs`) for a blended ×1 step
plus a ×2 upscale, a step measuring σ̂, alpha both ways, NAFNet + x2plus,
DRUNet measuring σ̂, and a reconstruction.

Measured (`tests/ai.rs`, a sky crop with σ = 8 noise, mean absolute error from
6.37 codes): DRUNet told σ 0.33, DRUNet measuring σ 0.51, SCUNet blind 0.71
(retired 2026-10-07, too slow to ship; a teacher now) — PIXL's kernel denoiser
1.12. The chain upscale and `Resampler::Ai` produce the
same bytes for the same model and tiles; a model step is bit-identical at 1 and
7 request threads.

**Models PIXL exports itself** (`tests/models/export/`: a pinned torch 2.14 CPU
toolchain, the architecture code vendored with its licence and commit, each
script checking the weights' SHA-256, verifying torch against ONNX Runtime and
re-exporting byte-identically), published on this repository's release
`models-r1` and fetched by `fetch.sh` with the GitHub CLI; `tests/ai_exported.rs`
runs them: FBCNN colour blind; NAFNet-GoPro width 32 (plain NAFNet; the global
average pool exported as a row mean then a column mean, because ONNX Runtime's
CPU `GlobalAveragePool` sums a frame in one `f32` run, 36 codes off at
720×1280); realesr-general-wdn-x4v3. On a q20 JPEG FBCNN gains +1.31 dB (median
crop) over libjpeg's decode; **give FBCNN the plain decode** (after a
reconstruction it gains less, having been trained on ordinary decodes). NAFNet
on a 9-px blur: 30.19 → 34.89 dB (median crop), 0.35 s per 512×384 on 8 CPU
threads. **Retired** (2026-10-04; `bindings/models/roster.json`'s
`retired` list, each with its reason and measurements; nothing packs, fetches or
tests them; remote copies kept until Playroom moves): FBCNN with QF (scores the
same as blind and needs the JPEG's quality), U²-Net (U²-Netp is nearly as good at
half the time and 1/38 the size), SAM 2.1 Small (no faster than Tiny, lower IoU,
ranks the wrong candidate first on the sky box), the x4v3 fp16 weights (slower on
x86, saves 2.5 MB). **SCUNet** went the same way for its
speed (about 10–15 min a photo in practice; 11.7× NAFNet SIDD's
time on RawNIND for +0.5 to +2.0 dB): NAFNet SIDD through CoreML with static
shapes is the shipped denoiser until Pass 103's student (in `models` since
Pass 95's rest, beside DRUNet, and PMRID for a RAW in Scene; demosaicnet
Bayer and X-Trans are Scene's learned demosaic, raw.md). Every retired model is
kept as a distillation teacher outside this repository (the roster's `kept_as_teacher`).

**`pixl-demosaic-v1` is for raw photos only**: single frames from Bayer and
X-Trans photo cameras. It is not for raw video or any other media: it saw none
in training, and nothing holds it steady from frame to frame.

**PIXL's own models** (0.20.0, decision 35): `pixl-demosaic-v1-bayer`
and `pixl-demosaic-v1-xtrans` (Scene's learned demosaic with a noise map,
raw.md) and `pixl-enhance-v1` (one `Model` step under `ModelSpace::PixlRgb`,
three trained `levels` that a host spreads into its `conditioning` and
`tiling`), trained and exported by PIXL (the training code is not in this
repository); Apache-2.0, assets of `models-r1` like the exports above;
`tests/ai_pixl_v1.rs` runs them (flat areas stay flat at every level, the
demosaics near the classic colour, a RAW then level 2 the same at any
thread count). An HDR source stays refused for the whole chain, PixlRgb
models included.

### `JpegReconstruct` (`src/enhance/jpeg.rs`)

A JPEG rebuilt from its **quantised DCT coefficients**, no pixel decode and no
model. It stands in for the decoder, so it must be `enhance[0]`, once, with
`input: Jpeg`. It rebuilds the base alone: a gain-map file takes
`gain_map: Base` (refused by `gain_map` without it, or with it on a file that
has none) and is refused under `ColorPolicy::Master`, which applies the map
(`enhance[0]`). A render from a master cache states the chain and runs none of
it: the rebuilt frame is in the cache.
- **Read.** A marker walk over the whole stream (SOF, every DQT in order, the
  table each component **latches at its first SOS** — a progressive file can
  redefine one between scans) and `tj3Transform` with `TJXOPT_NOOUTPUT |
  TJXOPT_COPYNONE` and a `customFilter` that copies each block row and skips the
  MCU dummy rows (item 23). Refused: 12-bit, lossless, hierarchical, CMYK/YCCK,
  component counts other than 1/3, a ratio outside {1, 2} per axis, luma not
  maximally sampled, subsampled RGB.
- **Solve** per component on its coded grid: minimise `TV(x) + α·TV(∇x) +
  (μ/2)·Σ_{AC} ((F − qQ)/Q)²` subject to every coefficient in `[(q − ½ + δ)Q, (q
  + ½ − δ)Q]`, δ = 0.01. PDHG (Chambolle–Pock), `L² = 8 + 64α²`, `τ = σ = 1/L`;
  the prox is exact per coefficient in the orthonormal block DCT; two phases per
  iteration over bands, no reduction, so thread-invariant by construction.
- **Chroma** to the frame by `ChromaUpsample::Triangle` (libjpeg's fancy filter
  in float) or `LumaGuided { radius, epsilon }` (fast guided filter on the
  chroma grid, `a·Y + b`). Required exactly when something is subsampled — a
  file fact, checked at read time (`enhance[0].chroma`).
- **Colour**: JFIF/T.871 YCbCr → RGB in `f64`, `/255`, **unclamped** (counted as
  `out_of_range_samples`; the egress clips).
- **The proof**: `requantised_mismatches` recounts every coefficient of the
  solved planes in `f64`: 0 on every test, 0 of 36 000 000 on the 24 MP file.
- **Why each term** (item 24; `tests/jpeg_reconstruct.rs` and a sweep over three
  crops × q30/q60/q92): pure TV flattens texture; μ on all coefficients keeps
  banding; μ on **AC only**, 500, α 0.5, 40 iterations: +0.2 to +0.9 dB over
  libjpeg's decode in all nine cases, and a q50 ramp's staircase back to a ramp.
  `LumaGuided` cuts the error beside a hard colour edge to a quarter and costs
  0.8 dB on q75 texture. `iterations: 0` is the exact float decode (libjpeg's
  planes within ±1). A reconstruction with iterations > 0 estimates detail
  beyond what the file determines; the graph report has no
  `LossReport.synthesised` flag.
  24 MP, 8 threads: 5.8 s for 40 iterations, 742 MB peak RSS.

## Models (`src/ai/`) and generative upscaling

Every caller-supplied model is described, never discovered. `src/ai/mod.rs`
holds the shared request types (always compiled):

- **`ModelRef`**: `Onnx(OnnxModel)`, or `Client { id, version }` for a model on
  the client's own runtime (Port A, [model-ports.md](model-ports.md#port-a-modelruntime)),
  which needs no feature. Everything below that names ONNX Runtime is the first's.
- **`OnnxModel`** (needs `enhance`): `model_path`, `runtime_library` (ONNX
  Runtime, loaded once per process: a request naming a different library is
  refused by name),
  `provider` (`Cpu`, `CoreMl { units, format, static_shapes, low_precision_gpu,
  cache }`, `Cuda { device }`, `DirectMl { device }`; a provider that cannot register
  is an error. Which nodes a registered provider runs is ONNX Runtime's: those
  it cannot run go to the CPU provider, the placement is not reported, and
  `ModelRan.provider` names the provider asked for), and `session` (`SessionSpec { threads,
  optimisation, deterministic, intra_op_spinning, dimensions, cpu_arena }`). ONNX Runtime's own defaults, CoreML's fp16
  included, are stated instead of inherited.
- **`CoreMl.cache: Option<CoreMlCache { dir, sha256 }>`** (0.21.0, OBS-4):
  ONNX Runtime's CoreML `ModelCacheDirectory`, so a compile happens once.
  The host owns `dir` (an existing, writable, absolute directory) and clears
  it; the engine never picks one. `sha256` is the model file's (the roster's
  pin), **verified against the file's bytes at every load** (`hash_ms`;
  about 1 s a GB), so the key is always the file compiled. Each load compiles
  into `<dir>/<key>`, `key = <sha256>-<16 hex>`, the second part the first
  8 bytes of the SHA-256 of a line naming the ONNX Runtime version, `units`,
  `format`, `static_shapes`, `low_precision_gpu`, the graph optimisation and
  `session.dimensions` (`ai::coreml_cache_key`); the engine makes that
  subdirectory, never `dir`. **Why the engine keys it:** ONNX Runtime's own
  cache key is the graph's structure and metadata, so a re-weighted model
  with the same graph (a retrained PIXL model) would reuse the old weights'
  compile; per-digest subdirectories make that impossible. The digest covers
  `model_path`'s bytes only (ONNX external-data files are not covered; no
  roster model has any). Refused by field: `….provider.CoreMl.cache.dir`
  (empty, relative; at load, not an existing directory or not writable) and
  `….cache.sha256` (not 64 lowercase hex; at load, not the file's), both
  before the runtime library is loaded (they need none, so a runtime that
  cannot load never hides them). **The file between the hash and the
  compile:** ONNX Runtime reads `model_path` again to compile it, so the
  file's length and modification time are taken at hashing and compared
  after the session is built; a change is refused by `….cache.sha256`. A
  rewrite in place that keeps both is not caught (the host owns the file and
  must not rewrite it while it loads). Never changes a sample. Reported as
  `CoreMlCacheUse { key, path, existed, hash_ms }` on
  `ModelSession::coreml_cache()` (Node `coremlCache`) and a benchmark case's
  `coreml_cache`; `existed` says an earlier compile was there, whether CoreML
  read it is ONNX Runtime's (the load time tells). Part of `ModelRef`'s
  equality. `ExecutionProvider` is no longer `Copy`. Tests:
  `ai::tests::the_coreml_cache_key_names_the_file_and_the_compile`,
  `tests/coreml_cache.rs` (refusals, `a_cache_field_is_refused_before_the_runtime_loads`
  and the keyed subdirectory on Linux;
  cold then warm, another file another key, and the same bytes on macOS).
  **Not yet measured on the Mac** (the cold and warm compile of NAFNet or
  SAM 3; OBS-7 rides on it).
- **`SessionSpec.cpu_arena`** (Pass 130): ONNX Runtime's CPU memory arena
  (`EnableCpuMemArena`), stated, for every provider (a CoreML, CUDA or
  DirectML session keeps its CPU-side tensors there; PIXL registers the CPU
  provider after the caller's with this setting, as ONNX Runtime appends it
  anyway). `true` (ONNX Runtime's default) keeps the largest working memory
  a run has needed until the session drops; `false` frees it after each run.
  Never changes a sample (`tests/ai_session.rs`). Part of `ModelRef`'s
  equality.
- **A dropped session gives its memory back** (Pass 130). glibc keeps what a
  dropped session freed until asked; each session PIXL builds (a
  `ModelSession`, or one a request builds for itself) calls `malloc_trim(0)`
  once it is gone (Linux, glibc), `malloc_zone_pressure_relief` on macOS
  (written, not yet measured: the Mac check is deferred), nothing elsewhere.
  Never changes a sample.
  - **Measured** (SAM 3's image encoder, Linux, 8 threads, one process, five
    cycles of load → ten embeddings → drop, GB resident):

    | | peak, 10 embeddings | after the drop |
    |---|---:|---:|
    | arena on, no trim (before) | 8.8–9.5 | 0.43–0.74 |
    | arena off, no trim | 3.4–3.7 | 0.73–2.82 |
    | arena on, trim | 8.8–9.1 | 0.15–0.16 |
    | arena off, trim | 3.5–3.7 | 0.17–0.18 |

    Fifty embeddings took 660 s with the arena and 671 s without.
    `MALLOC_ARENA_MAX=2` made the drop worse (0.22–2.22). The bar, RSS after
    the drop within 10% of before the load over cycles 2–5, holds with the
    trim at either arena setting (`tests/ai_session_memory.rs`, ignored).
  - **B1's ratchet in Node** (0.05 → 4.84 → 5.63 GB) is the same two
    effects: the binding's `close()` drops its `Arc` at once.
- **`SessionSpec.intra_op_spinning`** (Pass 114): ONNX Runtime's
  `session.intra_op.allow_spinning`, stated. `true` (ONNX Runtime's default)
  keeps the intra-op workers spinning after a run for lower latency between
  back-to-back runs; `false` lets an idle host sleep. Never changes a sample
  (`tests/ai_session.rs`). The probe session that reads a graph's inputs runs
  nothing and is fixed at `false`. PIXL never asks for parallel execution, so
  ONNX Runtime builds no inter-op pool and there is no inter-op setting. Part
  of `ModelRef`'s equality, so a session loaded one way is not reused for a
  request asking the other.
- **`SessionSpec.dimensions`** (Pass 95c): free input dimensions fixed by name
  (`DimensionOverride { name, value }`) through ONNX Runtime's
  `AddFreeDimensionOverrideByName` before the session is built, on any
  provider. The caller derives the values (a tiled model's from its
  `ModelInput::Fixed` size, batch 1); the roster names each model's
  dimensions. Refused by field: an empty or repeated name, a value outside
  `1..=65536` (`session.dimensions[i].name`/`.value`, before a byte is read);
  a name the graph's inputs do not have (when the model loads: ONNX Runtime
  would ignore it, and reports an applied one as fixed with no name, so the
  names are read first from a probe, a CPU session of its own, no
  optimisation, one thread, dropped before the real one is built: a second
  parse of the graph, paid only when `dimensions` is stated or
  `static_shapes` asked for); `CoreMl { static_shapes: true }` with any
  input dimension still free after the overrides (`model.provider`, naming
  them; an unnamed dimension cannot be fixed), read from the same probe, so
  it comes before the CoreML provider registers or compiles anything, on
  any platform (`tests/session_dimensions.rs`). A size that disagrees with the `Fixed`
  tiling, or `Dynamic` tiling on a fixed graph, is the loader's own refusal,
  unchanged. The overrides are part of the `ModelRef`, so of a
  `ModelSession`'s identity. **Why:** with free H × W, CoreML splits NAFNet
  into 80 partitions and leaves 155 nodes on the CPU, slower than the CPU
  alone; with them fixed it takes the graph whole: 393–488 ms/MP at 512² on
  the GPU, a 24 MP denoise in 16.2 s on the M2 Pro 16 GB (Pass 95a, ONNX
  Runtime alone, `tests/mac_timing.rs`). Through the engine with
  `dimensions` (Pass 95c, `nafnet_coreml_static_through_the_engine`, M2 Pro
  16 GB): 88 ms per 512² tile against the CPU's 738 ms at 8 threads; 24 MP
  (126 tiles) in **15.2 s** against 96.8 s, 101.6 dB from the CPU's output;
  the M1 8 GB unmeasured. The refusal fired there as on Linux, before
  CoreML compiled anything. **An override may change the model's own
  arithmetic**, as a session's `threads` may: with static shapes ONNX
  Runtime may choose other kernels and fusions, so NAFNet's output with its
  dimensions fixed is not byte-identical to the same tiles with them free,
  even on the CPU: at `Fixed` 128² on a 300 × 200 crop, 16 of 180,000
  samples differ, by 1 code at most, mean 0.0001
  (`tests/session_dimensions.rs`, Linux). What holds is
  item 20's: the same `SessionSpec`, dimensions included, gives the same
  bytes at any request thread count, and the overrides are part of a
  `ModelSession`'s identity, so a session never runs a request that states
  other dimensions.
- **`TensorSpec`** per image tensor: `name`, `layout` (`Nchw | Nhwc`), `order`
  (`Rgb | Bgr`), `element` (`F32 | F16`), `mean`/`std` (a `0..=1` sample enters
  as `(v − mean)/std`; 0–255 models are std 1/255, −1..1 models mean 0.5/std
  0.5). `TensorSpec::nchw_rgb_unit(name)` is the Real-ESRGAN convention.
  `ai::pack`/`ai::unpack` are the pure conversions; `unpack` clamps to `0..=1`
  and counts clamps beyond `CLIP_TOLERANCE` (half a 16-bit step).
- **`ModelInput`**: `Dynamic { tile, overlap, multiple }` or `Fixed { width,
  height, overlap }` (every window, and a smaller image, padded by edge
  replication to exactly that size). `src/ai/tiling.rs` sends each core with
  `overlap` of context and cross-fades neighbours over the **middle `overlap`
  pixels** of the `2·overlap` they share: the weights are an exact partition of
  unity (no weight plane, no division), and every contributing answer is at
  least `overlap/2` inside its window — a model whose reach is ≤ `overlap/2` is
  exactly seamless (`context_makes_a_neighbourhood_model_seamless`).
- **`ModelSpace`**: `Srgb` (into sRGB `f32`; out-of-sRGB colour clipped and
  counted in `input_clipped` — 9% of the P3 fixture's samples) or
  `PixlRgb` (below). `SourceEncoding` is gone (D17): every image a model is
  shown is linear PixlRGB, with no file encoding behind it.
- **`ModelSpace::PixlRgb { encoding: ModelEncoding::Log { gain, peak } }`**
  (Pass 137): the working space's linear
  samples through a stated curve, for a model trained on scene-linear
  pictures. With `n = ln(1 + gain·peak)`: in, `y = sign(x)·ln(1 +
  gain·min(|x|, peak))/n` in `−1..=1`; out, `x = sign(y)·(exp(min(|y|, 1)·n) −
  1)/gain` in `−peak..=peak`. Odd, so below black is kept; evaluated in `f64`
  and rounded once to `f32`; per sample, so no thread count or region changes
  it. At gain 64, peak 64 white reads 0.50 and 18% grey 0.30 (arithmetic, not
  a measurement). Refused by field unless both are finite, `gain > 0`
  (`….model_space.encoding.gain`) and `peak ≥ 1` (`….encoding.peak`). There
  is no default and no named preset: the numbers are the request's.
  **Taken** by `EnhancerRef` and by the nodes that show a frame to a grid
  (`ImageAnalysisKind::Segment`, `PromptEmbedding`'s encoder, the `Faces`
  detector; the graph's `ImageAnalysis` reads a linear PixlRGB image and
  refuses an HDR one by `inputs`). **Refused by field** on an `UpscalerRef`
  (`upscaler.model_space`, `enhance[i].model_space`), an `InpainterRef`
  (`retouch.steps[i].model.model_space`), with a face landmarker
  (`landmarks`: it reads its crops in the detector's space and states none)
  and with `MeasuredNoise`. A prompt embedding's guide luma is still
  `0..=1`.
- **A graph states the space it reads** (the pin): the custom metadata key
  `pixl.model_space` holds the request's own JSON for the field
  (`{"PixlRgb":{"encoding":{"Log":{"gain":64.0,"peak":64.0}}}}`, `"Srgb"`),
  written by the exporter (`pixltrain.export.pin`). When a model loads, a
  request that states another space is refused by `….model_space`, and
  `PixlRgb` on a graph that states nothing is refused the same way; a graph
  that states nothing runs in `Srgb` at the request's
  word, as every graph did. The curve's numbers are held in both languages by
  one file of test vectors (`the_log_curve_is_the_committed_vectors`); the
  engine's side by `tests/ai_encoding.rs`.

`src/ai/runtime.rs` (behind `enhance`) opens the library with `libloading`
before ort does and checks it loads, exports `OrtGetApiBase` and serves C API
version `ort::MINOR_VERSION` (17, ONNX Runtime ≥ 1.17); each failure is an `Io`
error the caller can fix in the same process. The handle stays open; the
version comes from `GetVersionString` on it. An ort load failure of a library
PIXL accepted is kept and refuses every later request (`stage: "load-runtime"`),
and DirectML is asked once (item 25). The graph is checked against the
description before a pixel is sent: the named input is the only one, rank 4,
batch 1, 3 channels on the declared layout's axis (a swapped layout refused as
`….input.layout`), element type, spatial dims against `ModelInput`
(`….tiling`), the named output and its element type. What a field can fix is
`InvalidRequest` naming it; the rest `PixlError::Model { stage }`.

**AI upscaling** is `EnhanceStep::Upscale(UpscalerRef { model, model_space,
input, output, scale (2..=4), tiling, then, alpha })`; `convert`'s
`Resampler::Ai`/`upscaler` are refused by the lowering ("an AI upscale is an
`Upscale` step in enhance"). `then` takes the model's output to a target that
is not exactly `scale ×` (`None` there is `InvalidRequest` naming
`upscaler.then`); `alpha` goes through the model as grey or through a kernel.
The `Enhance` node's `NodeReport.detail` carries the step's `ModelStepReport`:
`model: ModelRan` (the file, provider and ONNX Runtime release, or a client's id
and version), tiles, timings, `model_space`,
`input_clipped`, `output_clamped` and `non_finite`. An ONNX model without the `enhance`
feature is `NotImplemented` — it **must never quietly fall back to
Lanczos3**. `ToneMap`, a grade and PQ/HLG pixels are refused with it; run two
conversions.

**Measured** (`tests/ai.rs`, CPU, ONNX Runtime 1.28.2; x2plus was retired
2026-10-07, and `tests/ai.rs` now makes its ×2 with SPAN ×4 then Lanczos3
down, `UpscalerRef.then`): Real-ESRGAN x2plus beat
Lanczos3 on SSIM against the truth (0.952 vs 0.943) and realesr-general-x4v3 at
×4 (0.893 vs 0.841), at *lower* PSNR (GAN models trade fidelity for sharpness;
the tests assert SSIM). 64-px tiles with 16/24 px of context agree with one
pass at 64/71 dB. PIXL's ×4 output matches Microsoft's Python onnxruntime to 1
code in 4 of 1.2 M samples; the
model overshoots `0..=1` on 30% of samples, clamped and counted as Real-ESRGAN's
own code clamps. The committed synthetic models (`tests/models/synthetic/`,
`make.py`) reproduce the engine's nearest resize byte for byte in every
convention, through tiling and fixed windows.

### Measuring a device: `benchmark`

`benchmark(BenchmarkRequest { cases, repeats, budgets })`
(`src/ai/benchmark.rs`) is how a host learns what a device can afford (once per
device, or after an OS or driver update). It measures and never decides. Each
`BenchmarkCase { name, model: ModelRef, feed }` is one model on one provider;
the caller builds the matrix. `feed`:
- `Image { input: TensorSpec, width, height, conditioning }`: SplitMix64
  values, the same every call, conditioning `Stated` only (`MeasuredNoise`
  refused by name: no picture to measure);
- `Declared`: every declared input at its declared shape, zero-filled (a dynamic
  dimension makes the case unrunnable, reported rather than thrown);
- `Shapes { inputs: [FeedInput { name, shape }] }`: every input named once at a
  stated shape, zero-filled (`Int64`, `Int32`, `Bool` too); an input left out,
  one the model lacks, another rank or fixed dimension is the case's `error`.
  Refused by field: an empty list (`cases[i].feed.inputs`), a repeated or empty
  name (`….inputs[j].name`), a zero dimension or more than 2²⁸ elements
  (`….inputs[j].shape`).

`CaseReport`: `registered` (false for a `register …` stage failure; any other
failure is `registered: true` with the `error`), `load_ms`, `first_run_ms`,
`median_run_ms` (after the first; the slower middle for an even count),
`peak_memory_delta_mb` (resident memory sampled every 5 ms, `memory_method`
naming how; GPU/ANE memory is not resident), `output_shapes`, `repeatable`
(runs 2 and 3 the same bits), `fits` and `over`. The next case runs regardless;
only a request that cannot be measured at all is an error (validation, no
runtime, a second runtime — every case must name `cases[0]`'s). Nothing is kept
between calls, and it takes no loaded ONNX model (`sessions[i]`: load time is
measured); a client's model runs on its session in `sessions`, `load_ms` 0. `cancel`
(Pass 8) stops it between cases and runs and mid-run; a cancelled benchmark
reports nothing. **The memory figure depends on order** (freed memory is reused
without growing the resident set: x4v3 read +44 MB after x2plus, +113 MB alone;
SCUNet +1363 and +1736 MB in two runs): measure a model first in a fresh process
for its whole footprint. Without `enhance` an ONNX case is
`NotImplemented`. CLI `pixl
benchmark <model>… --ai-runtime … [--ai-provider p]… [--size N] [--repeats N]
[--ai-in name] [--declared | --shape name=AxBxC…] [--condition v | name=v]…`;
Node `benchmark(request)`.

Each model in its own process, at 256² on the CPU (i7-14700F, 8 threads, ONNX
Runtime 1.28.2, 5 runs; every one repeated bit for bit; rows marked retired are
off the roster since 2026-10-04):

| Model | Load | First run | Median run | Peak memory |
|---|---|---|---|---|
| Real-ESRGAN x2plus (→ 512²) | 547 ms | 915 ms | 805 ms | +403 MB |
| realesr-general-x4v3 (→ 1024²) | 24 ms | 254 ms | 250 ms | +113 MB |
| the same, computed in fp16 (retired) | 41 ms | 870 ms | 694 ms | +262 MB |
| realesr-general-wdn-x4v3 | 22 ms | 256 ms | 254 ms | +113 MB |
| NAFNet-GoPro-w32 | 727 ms | 97 ms | 94 ms | +260 MB |
| FBCNN blind | 538 ms | 431 ms | 500 ms | +939 MB |
| FBCNN with QF (retired) | 513 ms | 494 ms | 503 ms | +885 MB |
| DRUNet (σ plane) | 226 ms | 386 ms | 392 ms | +418 MB |
| SCUNet | 248 ms | 1246 ms | 849 ms | +1363 MB |

On an x86 CPU ONNX Runtime's fp16 kernels are slower than its f32 ones; the
speed gain of fp16 belongs to a GPU or the Neural Engine. SAM 2.1 Tiny: encoder
`--declared` median 778 ms, +1358 MB; decoder with one box median 12 ms.

### Inpainting: `RetouchStep::Remove`

`InpainterRef { model, model_space, input, mask: MaskTensor { name, layout,
element, hole, keep }, output, size: SegmentSize, fit: SegmentFit, resampler }`
(`src/ai/inpaint.rs`), the grid described as `SegmentFrame`'s is (`ai::grid`).
`Inpainter::load` checks the graph: exactly two inputs, the image and the mask
by name (another input refused by `….model`, a missing one by `….input.name` /
`….mask.name`); each batch one (or dynamic), rank 4, 3 / 1 channels on its
layout's axis (`….input.layout` / `….mask.layout`), of the declared element; the
same spatial size, equal to a fixed grid (`….size`); the named output of its
element. The synthetic `inpaint_const_nchw_f32` / `_fixed64` models prove it
exactly (`tests/ai_remove.rs`). LaMa (`lama_fp32.onnx`, Carve/LaMa-ONNX, 512²
fixed, output 0–255) ships as `@xuckless/pixl-model-lama` (Pass 14: the weights
are Apache-2.0 and the weights' licence governs, the model policy of 2026-10-02
— Places2's non-commercial terms recorded as provenance in its NOTICE): mean
error 0.047 in a pasted disc against content-aware fill's 0.051; softer than the
texture on dense foliage, and a crop over 512 px comes back enlarged.

### Segmentation: `ImageAnalysisKind::Segment`

`ImageAnalysis { analysis: Segment(SegmentFrame { region, segmenter, upsample,
refine, bounds_at, png, plane_longest }) }` (`src/ai/segment.rs`, behind
`enhance`) runs a fixed-class segmentation model
(`Segmenter::Classes(ClassSegmenter)`) once over the graph image and returns
`SegmentReport` as the node's `Measurement`: coverage planes as 16-bit
greyscale PNGs (`round(v × 65535)`, rounded once) the size of the **whole
graph frame** — so a plane passes `MaskShape::Raster`'s aspect check in a
`convert` with the same orientation and selects the same pixels at any output
size (`a_plane_is_a_mask_raster_as_it_stands`). The graph image must be whole
at the canvas origin and SDR (refused by `inputs` otherwise); the render's
threads, limits, cancel token and `Resources::model_sessions` are the call's.

The frame reaches the model exactly as described: into `model_space` (`Srgb`
or `PixlRgb`), clipped into `0..=1` and counted, grey as three equal
channels, alpha not shown; onto the grid (`SegmentSize::Fixed { width, height }`
or `LongestSide { longest, multiple }`, placed by `SegmentFit::Stretch` or
`Letterbox { fill, anchor: Centre | TopLeft }`, resized with the named
`resampler`, clipped again); scaled by `InputScale::Unit` or `ImageMax`
(U²-Net's `ToTensorLab` and rembg divide by the resized frame's largest sample,
letterbox excluded; the divisor reported), then packed through the
`TensorSpec`. The graph must take that one image input (`segmenter.input.*`,
`segmenter.size`).

Each `PlaneSource` names an output tensor (batch one, rank 4, `f32`/`f16`, its
class axis by `layout`), an `Activation` (`None` clamps and counts, `Sigmoid`,
`Softmax` across the class axis, `MinMax` = U²-Net's `normPRED` over the grid
pixels the frame covers), a **`quantity`** (Pass 95a: `PlaneQuantity::
Coverage`, `Depth` larger farther, or `Disparity` larger nearer; stated, echoed
on each `SegmentPlane`, no sample moved; `depth()` gives the `DepthQuantity` a
`DepthRange` reading the plane states; with `Softmax`, anything but `Coverage`
is refused by `….activation`) and the planes to keep, each named (unique across
the request). **`PlaneName.indices`** (0.19.0, Pass 95e) names one class or
several: several are summed after the activation into one plane (ADE20K's
tree, grass, plant, flower and palm as `vegetation`), allowed only with
`Softmax` or `None`, refused by `….planes[j].indices` otherwise or when
empty or repeated. The answer's grid may be any size (it covers the input grid's field);
the plane is first **cut to the grid pixels the frame covers**, so a kernel
never reaches into the letterbox (`the_letterbox_never_reaches_the_frame`;
`resize::resize_f32_rect`). `PlaneUpsample::Resample { kernel }`, or `Guided {
radius, epsilon }`: the fast guided filter, `a` and `b` on the frame's part of
the grid (`detail::guided_coefficients`), guided by the BT.709 luminance the
model was shown, boxes of `radius ×` the content's shorter side (at least one
grid pixel, refused by `upsample.radius`), resampled bilinearly, the plane `a ·
Y + b` with the frame's own luminance; clamped and counted. Every plane is
bit-identical at any `threads`.

**`refine: Option<Refine>`** (Pass 127b; `SegmentFrame` only) then snaps
each plane to the frame's edges with any of the masks' methods
(grading.md, Refine), at the plane's size, guided by the frame as the model
was shown it (its model space, RGB `0..=1`; under `PixlRgb` the curve-encoded
picture, `−1..=1`, which is negative only below black or out of gamut, so the
methods' epsilons and sigmas read the same for in-gamut pixels; kept whole by
`frame::show_with`
and resized bilinearly to `plane_longest`'s size), BT.709 weights for a
luminance guide, lengths fractions of the plane's shorter side; refused by
`refine.<Method>.<field>`. `clamped` counts the upsample's ringing; coverage,
bounds and PNG are the refined plane's. `PromptSegment` and the concept call
have no field: their embedding holds at most the luminance, and the colour
would cost 144 MB at 24 MP an embedding, so a host refines their planes in a
`MaskComponent::Raster`
(`a_refined_plane_snaps_a_coarse_edge_onto_the_frames_edge`).

**`plane_longest: Option<u32>`** (Pass 8; `SegmentFrame` and
`PromptSegmentRequest`) makes every plane at that longer side: the shorter
`round(short × L / long)` in exact integers, halves up, at least 1
(`segment::plane_size`), so the plane passes the raster aspect check. `Guided`
multiplies by the frame's luminance resized to it (`frame::luma_at`, bilinear,
widened; in `PromptSegment` from the embedding's u16 luminance every call, the
user's choice over keeping a second one in the embedding). Above the longer
side is refused by `plane_longest` (at validate in `SegmentFrame` and
`PromptSegmentRequest`); the longer side itself is the full-size plane byte for
byte. Bounds stay in frame pixels (`frame::in_frame`); the reports state
`plane_width`/`plane_height`.

**`region: Option<Region>`** (0.21.0, OBS-6; `SegmentFrame`) shows the
segmenter only that rectangle of the frame, as `FacesFrame` does: frame
pixels, inside the frame, `margin` 0 (`region.margin`), at least a pixel each
way (`region`). The rectangle goes onto the grid as a frame would (its pixels
decode), `margin` 0 (`region.margin`), at least a pixel each way
(`region`). The rectangle goes onto the grid as a frame would (its pixels
copied at the content's own size, else `resize_f32_rect`); a `Guided`
upsample follows the region's own luminance (`frame::show_with` makes the
guide of the rectangle) and `refine` reads the region's pixels. **Each plane
stays frame-sized** (or `plane_longest`-sized): the answer is brought to the
plane pixels whose centres lie inside the rectangle (column `i` when
`x ≤ (i + ½)·fw/pw < x + w`, exact integers, `segment::rect_in_plane`; at
the frame's size the rectangle itself) and every sample outside is 0, so
the plane drops into `MaskShape::Raster` unchanged; a rectangle covering no
plane pixel's centre is refused by `plane_longest`. `coverage` is over the
whole plane, bounds in frame pixels. The report adds `shown` (the rectangle,
frame pixels: the whole frame without a region) and `shown_in_plane` (the
plane pixels it covers). **It measures what it sees:** the planes are the
model's answer about the crop, never the whole frame's segmentation cut (a
segmenter's answer depends on its view; item 19 is for render ops). A region
that is the whole frame is no region, bit for bit (for `FacesFrame` too: a
whole-frame region without landmarks now takes the whole frame's resize).
Bit-identical at any `threads`. Tests:
`tests/segment.rs` (`a_region_is_shown_alone_and_its_planes_are_zero_outside_it`,
`a_region_that_is_the_whole_frame_is_no_region_bit_for_bit`,
`a_regions_planes_are_the_same_at_any_thread_count`,
`on_a_smaller_plane_a_region_covers_the_pixels_whose_centres_lie_inside_it`,
`a_regions_guide_and_refine_are_the_regions_own` (a region's plane pixels
equal the planes of the same rectangle cropped beforehand, Guided and
refined, at the frame's size and on a smaller plane),
`a_region_is_refused_by_its_field`; `tests/faces.rs::a_region_that_is_the_whole_frame_is_no_region`). Why: Selfie Multiclass reads 256², so a
half-body person is a few dozen of its pixels; Playroom ran it twice and
cropped the source itself (clothes 2.9 % → 10.9 % of the frame). The zoom
stays the host's decision.

`SegmentReport`: per plane `quantity`, `png`, `coverage` (the plane's mean, for
a depth plane too), `raw_min`/`raw_max` (before the
activation) and `clamped`; then frame size, `model: ModelRan`,
`model_space`, the grid and content rectangle, `input_clipped`,
`input_divisor`, `grey_as_rgb`, timings. **`MinMax` stretches a frame with
nothing salient to full range** (U²-Net's raw maximum on the road photograph is
0.14): `raw_max` tells the two apart. Refusals by field: the render's
`threads`, `segmenter.*`, `upsample.*`, and `inputs` (an HDR or off-origin
image); a PQ/HLG source is `Unsupported "segment of an hdr source"`. The
report is the node's `Measurement`; a host writes any `planes[i].png` and
passes `RasterRef::Png(path)` back (`PngBytes` in JSON).

**`bounds_at: Option<f32>`** (`0 < t ≤ 1`, refused by `bounds_at`) reports each
plane's `bounds: Option<MaskBounds>`: the smallest pixel rectangle holding every
sample *written* at or above `t` (`round(v × 65535) ≥ ⌈t × 65535⌉`, in `f32` as
the codes are computed) — what a host scanning the PNG finds, and the box to
hand a prompt segmenter; thread-independent. The shared frame and plane code is
`src/ai/frame.rs` (`show`, `part_of`, `plane_to_frame`);
`tests/segment.rs::the_plane_values_are_what_they_were` pins four
configurations' samples by digest.

Measured (`tests/segment.rs`, CPU, 8 threads): U²-Netp finds a shaded ball
pasted onto the photograph at IoU 0.995 (bilinear) / 0.992 (guided), coverage
within 0.001; a disc on a 32×24 grid comes back at mean error 0.030 bilinear,
0.0027 guided; U²-Netp runs in 180 ms. **U²-Net was retired** (2026-10-04;
 roster `retired`): U²-Netp is nearly as good at half the time and
1/38 the size. The tests run U²-Netp only.

### Faces: `ImageAnalysisKind::Faces` (Pass 95e)

`ImageAnalysis { analysis: Faces(FacesFrame { region, detector, landmarks }) }`
(`src/ai/faces.rs`, behind `enhance`) finds faces and reads each one; its
`Measurement` is `FaceReport`. Boxes, points and scores are things rather than
planes, so this is an analysis of its own, not a `Segmenter`.

**The front end is the graph image:** a linear PixlRGB image, whole at the
canvas origin and SDR (refused by `inputs` otherwise); the render's threads,
limits, cancel token and `Resources::model_sessions` are the call's. Every
coordinate is in that frame.

**`region: Option<Region>`** shows the detector only that rectangle (frame
pixels, `margin` 0, inside the frame, else refused by `region`). Coordinates
stay in frame pixels, and the landmark crops read the whole frame.
- **It is the route to small faces.** The detector sees the shown rectangle
  fitted into its grid. **The smallest face it finds reliably is 1/8 of
  the rectangle's longer side:** recall 0.99 at 1/8, 0.89 at 1/16, 0.22 at
  1/32 (CelebAMask-HQ faces pasted on a 6000 × 4000 canvas, Pass 95e).
- For smaller faces, a host runs a `Faces` analysis again on a region or tile
  of the frame. **The engine never tiles on its own judgement.**

**The detector** (`FaceDetector`):
- `model`, `decoder: FaceDecoder::YuNet2023`, `model_space`, `resampler`;
- **`grid`, stated and checked against the graph's square input**
  (`detector.grid`, a multiple of 32; YuNet 2023mar takes 640);
- `score`, `nms_iou`, `top_k` (OpenCV's names) and `max_faces`.

The frame is fitted into the grid at the top-left, the rest black, and
shown as BGR `0..=255`. **The decode and the suppression are OpenCV 4.x's
`FaceDetectorYN`, transcribed, not linked:**
- per stride, `sqrt(cls · obj)` against `score`;
- the box `(c + dx) · s`, `exp(dw) · s`;
- `NMSBoxes` on whole-pixel boxes, run only when more than one face was
  decoded (scores above `score`, a stable sort, `top_k`, greedy at
  `nms_iou`).

**Faces come in suppression's order.** On OpenCV's own network outputs the
decode matched to 6.1e-5 px; `tests/faces.rs` holds it at 1e-3 px against
OpenCV's detector, and it measured 3.1e-5.

**The landmarker** (`FaceLandmarker`): `model`, `decoder:
LandmarkDecoder::FaceMeshV2`, `crop_scale` (`1..=4`; MediaPipe's 1.5) and
optional `blendshapes`.
- **The crop is MediaPipe's:** the box squared on its longer side, scaled,
  turned so keypoint 0 → keypoint 1 is level. It is sampled to 256² through
  `warp::warp` with **unwidened** bilinear taps (`Sample.scale` 1) and
  zeros outside the frame, as MediaPipe and torch's `grid_sample` sample
  it. The 478 points map back into the frame.
- **The graphs are checked by shape:** `[N, 256, 256, 3]` in, the one
  `[.., 1434]` output; the blendshapes `[1, 146, 2]` → 52.
- **Against the Python pipeline the bars measured:** landmarks within
  1e-4 px, blendshapes within 2e-5.
- **Each model runs on its own session in turn,** never two held at once
  (item 39).

**Each `Face`:**
- `bounds`, `score`, five `keypoints`. Keypoint 0 is the image-left eye of
  an upright face.
- `crop` (centre, side, rotation).
- 478 `landmarks` (x, y in frame pixels, z relative, in pixels).
- **`outlines`: `Polygon`s ready for `MaskShape::Polygon`,** points as
  fractions of the frame, clipped into it: `left_eye`, `right_eye`,
  `left_brow`, `right_brow`, `lips` (outer and inner rings, `EvenOdd`),
  `inner_mouth` (the inner ring, an outline and not a teeth segmentation)
  and `oval`.
- 52 `blendshapes` in MediaPipe's order.

The index lists are MediaPipe's (`face_mesh_connections.py`,
`face_blendshapes_graph.cc` at `f6988c4`, Apache-2.0, attributed in
`faces.rs`).

**Sidedness (item 78):** `left_*` is the **subject's** left, the image's
right of a face looking at the camera (measured on CelebAMask-HQ). The
blendshapes keep ARKit's names; **which eye `eyeBlinkLeft` means is
unverified, and blink is unmeasured**.

**The figures,** a stated stopgap; the detector and face-parts students are
Pass 103's:

| Measure | Set | Figure | Verdict |
|---|---|---|---|
| one face per portrait | CelebAMask-HQ, 1,000 | 97.4 % | bar 99 %: fail |
| lips (outer ring) | CelebAMask-HQ | 0.854 | pass |
| eyes | CelebAMask-HQ | 0.752 | pass |
| oval | CelebAMask-HQ | 0.803 | bar 0.85: fail |
| eyes | LaPa test, 2,000 | 0.662 | pass |
| inner mouth | LaPa test | 0.663 | pass |
| lips | LaPa test | 0.663 | bar 0.70: fail |
| brows | LaPa test | 0.404 | bar 0.50: fail; **beta** |

**Refused by field:**
- `region` / `region.margin`;
- `detector.grid` (also a graph whose input is not that square);
- `detector.resampler`, `.score`, `.nms_iou`, `.top_k`, `.max_faces`;
- `detector.decoder` (YuNet's twelve outputs missing);
- `landmarks.crop_scale`;
- `landmarks.decoder` (a graph that is not Face Mesh's shape);
- `landmarks.blendshapes`;
- `inputs` (an HDR image, a frame not at the origin, or one with camera planes
  where the analysis cannot use them), which are shared with `Segment`.

### Prompted segmentation: `PromptEmbedding`, `PromptSegment` (S7)

A prompt segmenter (SAM 2.1 and its family) is an expensive image encoder, run
once per frame, and a cheap decoder, run once per prompt (`src/ai/prompt.rs`,
`src/ai/embedding.rs`; behind `enhance` for running, always compiled for the
types).

- **`ImageAnalysis { analysis: PromptEmbedding { encoder: PromptEncoder, guide }
  }`.** The graph image is shown to the encoder exactly as `Segment` shows it
  (`frame::show`; `PromptEncoder` has `ClassSegmenter`'s fields, refused the
  same way under `encoder.*`) and the named outputs (`embedding: Vec<String>`,
  each a float output: `encoder.embedding[i]`) are kept. The node's
  `Measurement` is the `Arc<PromptEmbedding>`, the caller's object; it can also
  be read back from bytes with `PromptEmbedding::from_bytes`.
- **`PromptEmbedding`** holds the tensors, `provenance()` (the encoder,
  `ModelIdentity::File { sha256 }` or `Client { id, version }`, frame size, orientation, `lens_applied`, model space, grid and
  content rectangle, each tensor's name and shape, `guide`) and `report()`
  (timings incl. `hash_ms`; `None` after `from_bytes`). With `guide: true` it
  also keeps the frame's BT.709 luminance as u16 and the grid content's as f32
  (48 MB more at 24 MP), which `Guided` needs; without it a decode refuses
  Guided by `upsample`. `to_bytes`/`from_bytes`: the versioned, checksummed
  format (item 40). Identity `PartialEq`.
- **`PromptSegment { request: PromptSegmentRequest { embedding: None, decoder:
  PromptDecoder, prompt: Prompt { rect, points, mask_input }, candidates,
  activation, upsample, bounds_at, png, threads, sessions } }`** — a graph node
  taking the embedding `Measurement` on its `embedding` port and returning
  `PromptSegmentReport` as its `Measurement` (the port supplies the embedding;
  `Resources::model_sessions` and the render's cancel token supply the rest).
  `PromptDecoder` names the file,
  `encoder: ModelIdentity` (the encoder it pairs with; an embedding from another
  encoder is refused by `decoder.encoder`) and the six tensor names. The
  graph must take exactly the embedding's tensors (else `embedding`) and the
  four prompt inputs (`decoder.point_coords` … when missing; anything else
  `decoder.model`), all `f32`, `mask_input` of fixed `h × w`. Fed: the embedding
  by reference (`TensorRef`, no copy per drag); `point_coords [1, N, 2]`, the
  box's corners first (labels 2, 3) then clicks (1 fg, 0 bg), each on the
  encoder's grid (`report.fed` echoes them); `mask_input` (a previous plane's
  `logits`, else zeros) and `has_mask_input`. Read: `masks [1, K, h', w']` and
  `iou_predictions`. `Candidates::All | Index(n) | HighestPredictedIou` (lowest
  index on a tie, NaN never wins; an index past K refused by `candidates`), no
  default. Each chosen candidate goes through `frame::part_of` /
  `plane_to_frame` and reports `predicted_iou`, the PNG, coverage, raw extremes,
  clamps, bounds and its raw `logits` for the next `mask_input`. The engine
  applies no threshold.
- **Prompt refusals:** no box and no click (`prompt`); a box not inside `0..=1`
  or empty (`prompt.rect`); a click outside (`prompt.points[i].at.x`); more than
  64 clicks (`prompt.points`); a non-finite mask value.
- Both nodes take the render's `cancel` (Pass 8): the encoder or decoder is
  stopped mid-run. A decode reads no source, so a decode against another frame
  cannot be refused there; `convert`'s raster aspect check is where a mismatch
  is caught.
- **SAM 2.1 Hiera-Tiny and Base+** (`sam2-1-hiera-tiny`,
  `sam2-1-hiera-base-plus`, kind `prompt_segmenter`, on `models-r1` from
  vietanhdev's exporter). Graph confirmed 2026-10-01 (`docs/ai/sam_depth.md`):
  encoder `image [1,3,1024,1024]` f32 → `high_res_feats_0/1`, `image_embed`;
  decoder inputs all f32, `mask_input [L,1,256,256]` fixed, outputs `masks
  [L,3,256,256]`, `iou_predictions [L,3]`. Encoder: Srgb, ImageNet mean/std,
  Unit, Fixed 1024² Stretch, Bilinear. Each size has its own decoder (paired by
  `encoder`). Base+'s float32 encoder (277 MB) is over the 256 MB package
  cap, so it ships with weights stored as float16 and computed in float32
  (`fp16_storage.py --features 1024x1024 --max-relative 0.05`, 139 MB;
  `image_embed` moves at most 1.1%, masks at IoU 1.000 / 0.9995). **Small was
  retired** (2026-10-04; roster `retired`): no faster than Tiny, a
  lower IoU, and the wrong candidate first on the sky box; the sky test asks
  Tiny and Base+ to rank the sky first. Retired entries keep their pins and
  refs; nothing packs, fetches or tests them, and `models-r1`'s copies stay.
- **Measured** (`tests/segment_prompt.rs`): the synthetic pair
  (`tests/models/synthetic/sam_*`) holds the geometry, labels, mask input,
  candidates, the byte format, 1 = 7 threads, orientation and every refusal
  exactly. SAM 2.1 Tiny on the pasted ball, a box 4 px around it: IoU 0.994
  bilinear, 0.996 guided, bounds within a pixel; a sky box selects the sky
  (0.997, 0 on road and trees). 24 MP, 8 threads: encoder ~0.7–1.1 s (Base+
  1.8 s); per box on a session at `plane_longest: 2048` median 29 ms (Guided 62
  ms, over the 50 ms aimed at — keeping a preview-size luminance in the
  embedding would take the resize off each drag), full-size plane 136–208 ms.
  The embedding is 16 MiB of tensors, 69 MB with the guide. The SAM encoder
  cancelled halfway returns 26 ms after the cancel.
- `PromptEmbedding` is a caller-owned object: `provenance()`, `report()`,
  `to_bytes()` and `from_bytes()`. `PromptSegment` puts its planes in
  `PromptSegmentReport` (`png` bytes and `logits` f32 samples).

**Concept segmentation and the pending models** (`src/ai/concept.rs`
`segment_concept` for SAM 3 and EfficientSAM3, `src/ai/clip_bpe.rs`,
`tests/segment_concept.rs`, `tests/ai_pending.rs`, the roster's `pending` list;
Pass 91). It moved to 0.19.0.

### Keeping a model loaded: `ModelSession`

`ModelSession::load(model: ModelRef, cancel: Option<Arc<CancelToken>>)`
(`src/ai/session.rs`, caller-owned; an ONNX model's, `NotImplemented` without
`enhance` after `model.*` is validated; a client's is made by
`ModelSession::client(id, version, runtime)`) builds the session as a request would and keeps it
until the caller drops it. `cancel` (0.21.0, OBS-5; a clean break, `None`
where a host has no token) is checked between the load's steps and gives
`Cancelled { stage: "load" }`; ONNX Runtime's build of the session (a
CoreML compile included) cannot be stopped and finishes first — see
[surface.md](surface.md) "A model's load".
`ConvertRequest` takes `sessions: Vec<Arc<ModelSession>>`, and a graph render
takes them in `Resources::model_sessions` (matching either way is by exact
`ModelRef`):
- **Matching is exact.** A request model whose `ModelRef` equals a session's
  `model()` (path, runtime library, provider, session spec) runs on it
  (`session::acquire`, at every load site). `validate` checks statically
  (`session::check` over `enhance[i].model`, `retouch.steps[j].model.model`,
  `raw.mosaic_denoise.model` under `RawMode::Scene`, a model node's `model`
  field such as `segmenter.model`, `encoder.model`, `decoder.model`): a session
  no use matches, or two of one model, refused by `sessions[i]`; a client's model
  with no session, by its own field. A session
  matching only a step that never runs is accepted and left unused. A graph's
  `Resources::model_sessions` serve every node, so one no node uses is left
  alone.
- **One run at a time**, a client's runtime too. A mutex; calls queue and each model report
  says `session_wait_ms: Some(ms)` with `model_load_ms: 0` (`None` when the call
  loaded its own). A waiting call with a token stops waiting when it is
  cancelled (the lock tried every 5 ms; 0.21.0, OBS-5). A poisoned
  lock is refused by `sessions[i]`. Item 39 keeps it deadlock-free.
- The graph is still checked on every call (a ×1 model's session handed to a ×2
  upscaler is refused by `upscaler.scale`).
- Output is byte for byte a fresh load's (`tests/ai_session.rs`).

`tests/images/` holds **source images only**; the suite writes everything it
produces into a temp directory.
