# Layout of the repository

Current tree after the graph refactor (2026-12-15). The engine's contracts live in
[surface.md](surface.md) and [graph.md](graph.md); the index is
[CLAUDE.md](../../CLAUDE.md).

## Top level

- `Cargo.toml` / `Cargo.lock` — the engine crate; `bindings/node` is the other
  workspace member; `libraw-src` is a workspace crate linked through the shim.
- `build.rs` — links libjxl (pkg-config or `vendored-jxl`) and sets the rpaths
  that find `pixl_libraw`.
- Sources `src/`, tests `tests/`, examples `examples/`, fuzz targets `fuzz/`,
  dev tools `tools/`, CI `ci/` and `.github/workflows/`, docs `docs/`, agent
  skill `skills/`, Node/model/agent packages `bindings/`.
- `data/camera-colour/` — PIXL's compiled camera database and its notices;
  `data/look/` — the PIXL looks (`pixl-v1.json`, `pixl-v2.json`).
- `examples/pixl.rs` — the CLI over the engine (`probe`, `convert`, `transcode`,
  `suggest` and the graph-era commands); `examples/schema.rs` writes
  `bindings/agent/manifest/engine.schema.json`;
  `examples/make_hdr_fixture.rs` made the PQ/HLG fixtures.

## `src/`

### Public surface and shared infrastructure

- `lib.rs` — `probe`, `convert` (lowering over `graph::lower::convert`),
  `transcode`, `suggest_encode`, the analysis/concept/benchmark/layout/design
  entry points, and the public `use` list.
- `request.rs` — the request model (`ConvertRequest`, `SourceInfo`, encoding
  and report payload types) and validation.
- `graph/` — the one typed graph:
  - `mod.rs`, `value.rs`, `curve.rs`, `plan.rs`, `render.rs`, `cache.rs`,
    `edit.rs`, `query.rs`, `lower/mod.rs` and the lowerings
    (`convert.rs`, `document.rs`, `comp.rs`, `timeline.rs`, `masks.rs`,
    `styles.rs`, `layered_files.rs`, `gltf.rs`, `eps.rs`, `pdf/`).
  - `nodes/`: `mod.rs` (the `node_kinds!` list and `Op` trait), basic nodes
    (`constant`, `math`, `solid`, `still`, `composite`, `grade_ops`, `crop`,
    `place`, `retime`, `transform3`, `subgraph`, `pixel_source`, `gpu_frame_read`),
    and families `anim/`, `audio/`, `comp/`, `document/`, `effects/`,
    `motion/`, `multi/`, `pipeline/` (the convert pipeline nodes), `planes/`
    (masks and planes), `print/`, `scene/` (3D), `text/`, `time/`.
- `error.rs` — `PixlError`; `sanity.rs` — post-node checks and `CheckReport`;
  `limits.rs` — `Limits` and header/first-size caps; `par.rs` — caller-sized
  scoped threads; `cancel.rs` — `CancelToken`, `Cancel` and progress;
  `atomic_write.rs` — whole-file sink writes; `held.rs` — held measurement
  values carried by `RenderCache::pin`.
- `time.rs` — `Rational`, `Time`, `FrameRate`, timecode.
- `expr.rs` — the expression parser/evaluator used by curves and `Math`.
- `image.rs` — `Image` and `Meta`; `metadata.rs` — EXIF/ICC/XMP/IPTC
  containers; `exif.rs` — TIFF/EXIF reader and writer.
- `source_info.rs` — per-format records `probe` fills; `suggest.rs` —
  `suggest_encode`.

### Pipeline building blocks (called by graph nodes)

- `color/` — `mod.rs` (policies, spaces, transfer gates), `cms.rs` (Little
  CMS and analytic path), `hdr.rs` (PQ/HLG, operators, limits),
  `master.rs` (the built-in master numbers, tone map, guard, gamut),
  `pixlrgb.rs` (working space and guard), `grade.rs` (grade model and
  internal `GradeReport`), `grade_run.rs` (grade executor), `mask.rs`
  (mask model and internal `MaskReport`), `mask_run.rs` + `mask_raster.rs`,
  `mask_stroke.rs`, `mask_plane.rs`, `mask_snap.rs`, `detail.rs`, `denoise.rs`,
  `effects.rs`, `glow.rs`, `overlay.rs`, `lut.rs`, `perceptual.rs`,
  `smoothing.rs`, `laplacian.rs`, `log.rs`, `dither.rs`, `white_balance.rs`,
  `apply.rs` (shared frames and colour helpers).
- `framing.rs` — orientation, straighten/crop, region/window, `FramingPlan`.
- `lens.rs`, `warp.rs` — lens models, flat-field, sampler and warp.
- `retouch/` — `mod.rs` (request/plan/steps), `heal.rs`, `fill.rs`,
  `remove.rs`, `suggest.rs`.
- `upright.rs`, `lines.rs`, `lateral_ca.rs` — upright and lateral-CA maths
  (the graph exposes them through `ImageAnalysis`; `upright_from_lines` stays
  a free function).
- `mask_measure.rs` — the mask/depth agreement maths (node `MaskMeasure`).
- `analyze.rs`, `analyze/scopes.rs` — `Measure`/`ImageStats`, the `Measure`
  request type and scopes; the old free `analyze`, `focus` and `phash` are
  gone (see `graph.md` "Not yet").
- `resize.rs` — resampling, alpha split/merge, depth/channel conversion.

### Formats and codecs

- `decode/` — one module per input (`jpeg`, `png`, `heif`, `heif_ycbcr`,
  `jxl`, `tiff`, `webp`, `psd`, `gif`) plus `mod.rs` (sniff/check/capped
  decode).
- `encode/` — `jpeg`, `png`, `heif` (AVIF) + `heif_sys`, `jxl`, `tiff`,
  `webp`, `pixels`, and `mod.rs`.
- `dng/` — `container`, `ljpeg`, `read`, `write`, `opcode`, `lens` (DNG
  1.7.1 reader/writer and opcodes).
- `raw/` — `mod.rs`, `libraw.rs` (shim wrapper), `sensor.rs`, `bands.rs`,
  `develop.rs`, `profile.rs`, `database.rs`, `look.rs`,
  `demosaic_model.rs`, `exif.rs`; `raw_scene.rs` (Scene develop),
  `raw_noise.rs` (the `RawNoise` node's reader).
- `demosaic/` — `mod.rs`, `ppg.rs`, `ahd.rs`, `markesteijn.rs`, `r2.rs`
  (test reference).
- `gainmap/` — `mod.rs`, `iso.rs`, `xmp.rs`, `apple.rs`, `mpf.rs`,
  `heif_boxes.rs`, `read.rs`, `apply.rs`, `write.rs`.
- `ai/` — model request types (`mod.rs`), `runtime.rs` (ONNX Runtime load and
  graph checks), `tiling.rs`, `grid.rs`, `frame.rs`, `session.rs`,
  `benchmark.rs`, `segment.rs`, `faces.rs`, `prompt.rs`, `embedding.rs`,
  `inpaint.rs`, `concept.rs`, `clip_bpe.rs`.
- `enhance/` — `mod.rs` (the enhance chain) and `jpeg.rs`
  (`JpegReconstruct`).

### Port data models and other domain modules

The ported document/comp/video features keep their data models and lower onto
the graph (`graph/lower/`); their old evaluators are deleted:
`document.rs`, `comp.rs`, `video.rs`, `anim.rs`, `design.rs`, `expand.rs`,
`layout.rs`, `lottie.rs`, `svg_import.rs`, `keying.rs`, `tracking.rs`,
`clipfx.rs`, `multi.rs`, `print.rs`, `vector_ops.rs`, `pdf/` (pure-Rust PDF
reader used by the importer), and `text/` (fonts, shaping, layout, outlines).

### GPU, schema, build glue

- `gpu/` — `mod.rs`, `device.rs`, `spec.rs` (WGSL `OpSpec`s and parity
  classes), `kernels.rs` (packers), `exec.rs` (resident buffers, transfers),
  `parity.rs`, `texture.rs` (a platform's textures in and out), `master.rs`, `dehaze.rs`, `laplacian.rs`, `effects.rs`, the
  `*.wgsl` templates and kernels, and the generated `prelude.rs`/`prelude.wgsl`.
  Kernels are behind the `gpu` feature; Metal and Vulkan are selected by
  `GpuBackend` (WebGPU is refused).
- `schema/` — `mod.rs` (`engine_schema`) and `hints.rs` (`x-pixl` hints).
- `jxl_sys.rs`, `libraw_sys.rs` — committed bindgen declarations.

## Tests and fixtures

`tests/` holds the integration suites; most drive `convert`, `graph::render` or
the lowerings directly and re-read outputs with the engine's decoders. Grouped
by subject:

- Codecs and end to end: `conversions`, `avif`, `heic`, `heif_open`, `dng`,
  `raw_*`, `libraw`, `pixels_sink`, `raster_formats`, `profile_*`, `avif`,
  `gainmap`, `master_cache`, `atomic_write`, `preview_probe`, `suggest`,
  `limits`, `mosaic_denoise`, `develop_knee`, `jpeg_reconstruct`.
- Colour and master: `hdr`, `master`, `gamut`, `tone_map_hue`, `raw_hdr`,
  `log_space`, `dcp`, `colour_accuracy`, `pixlrgb`, `tone_base`, `smoothing*`.
- Grade, masks, geometry and retouch: `grading`, `masking`, `additive`,
  `effects`, `detail`, `looks`, `inspect`, `held`, `held_refine`,
  `region_reach`, `output_sharpen`, `overlay`, `sanity*`, `framing`,
  `transform`, `lens`, `fringe`, `upright`, `retouch`, `ai_remove`,
  `denoise_export`.
- Analysis and nodes: `analyze`, `measure`, `scopes`, `mask_measure`,
  `focus` (retired; explains the deleted culling measures), `cancel`.
- Models: `ai`, `ai_*`, `segment*`, `faces`, `named_masks_rescore`,
  `roster_*`, `models_manifest`, `session_dimensions`, `coreml_cache`,
  `mac_timing`.
- Other: `expr`, `lottie`, `schema`, `build_commit`, `gpu`, `grade_input`,
  `pixels_sink`.
- Directories: `tests/images/` source fixtures, `tests/colour/`,
  `tests/raws/`, `tests/heic/`, `tests/models/` (fetch scripts, synthetic
  models, export scripts), `tests/fixtures/`.

A missing fixture fails a test, never skips.

## Docs, skill and bindings

- `docs/engine/` — the living contracts (`graph.md`, `surface.md`,
  `colour.md`, `grading.md`, `geometry.md`, `raw.md`, `dng.md`, `formats.md`,
  `text.md`, `scene.md`, `import.md`, `master.md`, `gain-maps.md`,
  `enhance-ai.md`, `errors.md`, `pitfalls.md`, `building.md`, `shipping.md`,
  `sanity-audit.md`, `plugins.md`, `layout.md`).
- `docs/integration.md` — a host's entry point into those docs.
- `docs/agent/`, `docs/ai/`, `docs/pixlrgb/`, `docs/avif/`,
`docs/guide/` — topic material and long-form guides.
- `skills/pixl-engine/` — the agent skill (`SKILL.md`, references by topic,
  `apis.txt`); `skills/check.mjs` checks links/anchors and `apis.txt`.
- `bindings/node/` — the Node binding and its platform package stubs
  (`bindings/node/npm/*/package.json`). The published 0.22.0 package has the
  pre-graph API. `bindings/models/` (`roster.json`, resolver) and `bindings/agent/`
  (`@xuckless/pixl-agent`) share the engine version held by
  `check-versions.mjs`.
- `ci/`, `.github/`, `fuzz/` — build image and CI workflows, fuzz targets and
  seeds, and the release/packaging scripts.
