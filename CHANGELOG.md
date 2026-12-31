# Changelog

## 0.23.0 (2026-12-30)

The first open-source release, under MPL-2.0, and the first on the one graph:
photo, video, sound, vector, type, design, 3D and effects. Released as source,
for Rust and C. The npm packages stay at 0.22.0.

### ⚠ BREAKING CHANGES

* **graph:** `FrameProvider::frame` answers a `Frame`: `Frame::Picture(image)`, or a decoder's own buffer as `Frame::Memory`.
* **graph:** the one typed graph (`src/graph/`, behind `presets`) replaces the old evaluation paths (2026-12-14 refactor). `convert` now lowers `ConvertRequest` onto nodes, renders it through `graph::render` and returns `ConvertGraphReport { written, render }`; the old `ConvertReport`, its stage report fields and `ColorReport`/`LossReport` fields on `convert` are gone.
* **request:** the clean break removes `linear_resample`, `grade_device`, `held`, `mask_planes` and `hold_refines` from `ConvertRequest`; the graph always works in linear PixlRGB with straight alpha and one rounding at the sink. `Resampler::Ai`/`upscaler` are refused by the lowering in favour of an `EnhanceStep::Upscale` step.
* **analysis:** the free file-reading calls (`analyze`, `segment`, `faces`, `measure_mask`, `raw_noise`, `region_reach`, `prompt_embedding`, `segment_prompt`, `suggest_upright`, `suggest_lateral_ca`, `suggest_heal_source`) are removed; their graph equivalents are `Measure`, `ImageAnalysis`, `MaskMeasure`, `RawNoise` and `PromptSegment` nodes returning `Measurement` values. The old `focus`, `phash` and `weights` measures have no node yet.
* **port evaluators:** `composite_document`, `render_comp`, `render_at`, `render_range`, the old `convert` executor and the session/render-queue history evaluators are deleted; `Document`, `Comp`, `Timeline` and the imported-layer data models stay as lowering inputs. History, snapshots, project I/O, the render queue and the playback clock move to the host.
* **docs/skill:** the living docs and skill no longer refer to the deleted report and request types.

### Features

* **codecs:** plug in any decoder and encoder: `MemoryFrameRead` and `EncodeFrame` take and make NV12, P010, I420, v210 and the other common layouts with the matrix, range and siting stated; `pcm` does the same for sound; `pixl_frame_source` takes a decoder as C callbacks. `ColorSpaceRef::Rec709` names HD video. [The guide](docs/guide/bring-your-own-codec.md) says what does not work.
* **graph:** `Graph`/`Node`/`Uid`/`Value`/`Plan`/`Op`, `Curve` (constant, keys, expression, driven), `Reach`, node keys, caller-owned `RenderCache` with pinning, `apply_edits` with an exact inverse, and `render(RenderRequest)` with per-node reports, sanity checks and transfers.
* **nodes:** the convert pipeline as nodes (decode/RAW/preview/reconstruct, enhance, lens, retouch, tone map/expand/master, framing/resample, grade ops, measurement/inspection, encode/gain map/master cache); mask and plane nodes; document/layout/design/expansion nodes; comp/timeline/audio/effects/motion/keying/tracking nodes; layered-file importers (PSD/GIF/TIFF), SVG, PDF/AI, EPS preview and glTF; text shaping/layout/outlines with caller fonts; scenes, cameras and lights.
* **gpu:** the S6 graph GPU executor with resident values and per-node/per-graph parity classes; 84 of the 102 pixel-producing node kinds have kernels, and all 84 pass the CPU oracle's stated parity budget on the RTX 5060 over Vulkan. They pass on Metal too (M2 Pro). DX12 is dropped: Windows runs on Vulkan. A node without a kernel is refused by `nodes[<uid>]` and never falls back to the CPU. The master's f32 ICtCp hold has its own `Transcendental` parity class, and `GradeReport.clamped_samples` reports `ClampedSamples::NotCounted` on the GPU.
* **gpu:** a RAW's scene develop on the device (PPG, AHD, Markesteijn, cell means, every highlight step, a DCP's tables; a learned demosaic keeps its stated provider and is finished on the device), and a render recorded whole, with the pointwise edits of consecutive nodes in one pass. A 60 MP RAW with three edits takes 0.8 s on an RTX 5060 against 6.9 s on 8 CPU threads.
* **gpu:** every grade op on the device (the spatial ops, Qualifier, Denoise, PerceptualHsl, Density, smoothing, the guided Tone base), in every space PIXL defines, with masked groups, layer masks, blends and Adjustment.
* **fuzz:** parser fuzz targets for the new SVG, PDF, PSD, GIF, layered-TIFF and expression parsers join the codec/RAW targets.
* **npm:** the `bindings/node/npm/*` platform package stubs move from 0.10.1 to 0.22.0 so they match `bindings/node/package.json` for publishing.

### Build

* **rust:** Rust 1.101 and edition 2024.
* **x86-64:** every build uses AVX2 (x86-64-v3): an Intel CPU from 2013 or an AMD one from 2015 is needed.

### Security

* **deps:** serde_json 1.0.158 fixes three published flaws in reading untrusted JSON (RUSTSEC-2026-0649, 0650, 0659); glTF and Lottie files are read through it.

### Bug Fixes

* **node:** the addon's build finds pixl_libraw in Cargo 1.101's new target layout.
* **convert:** a file that is not the format the request names is `FormatMismatch` again, before anything else reads it.
* **gpu:** PQ is computed to about 2e-6 on the device (5.6e-5 before), and a RAW's PPG demosaic makes the CPU's choices on Metal.
* **grade:** a keyed mask on a `Masked` group in an encoded, log or HDR stage reads the picture in the space it names; it read the stage's values as if they were linear, and selected other pixels than the same mask on a layer.
* **gpu:** isolated groups and nested comps render on the device (their `Subgraph` is inlined into the pass), as do dashed strokes, width profiles and pattern paints; a blurred coverage plane no longer rounds past 1 and fails the check.
* **convert:** a refined `Masked` group in an encoded stage mixes in its stage's space, as every other group does.

### Refactoring

* **deletion pass:** old evaluators and their request/report surfaces are removed rather than deprecated; living docs are updated for the graph era (`docs/engine/graph.md`, `surface.md`, `layout.md`, `docs/integration.md`), and `skills/pixl-engine/apis.txt` and topic pages drop the deleted names.
* **tests:** the integration suites and examples are ported to the graph API (`convert`/`ConvertGraphReport`, `graph::render`, `NodeReport` details and the graph measurement nodes), with tests that only exercised deleted culling measures retired.
* **bindings:** `bindings/node`, `@xuckless/pixl-models` and `@xuckless/pixl-agent` stay at the published 0.22.0 surface while the graph refactor finishes (TODO D4/D6); the Node binding is rebuilt on the graph API in S11.

## 0.22.0 (2026-10-18)


### ⚠ BREAKING CHANGES

* **agent:** the unused edit code leaves (decision 47): requestPatch, buildProposal, planSeries, EDITS, LEVEL and the offsets
* **agent:** @xuckless/pixl-auto becomes @xuckless/pixl-agent: the edit document, its tools and the controls; the brain removed (decision 46, C1)
* **enhance:** a PQ/HLG source through a chain of PixlRgb model steps stays HDR (F7, decision 46)

### Features

* **agent:** @xuckless/pixl-auto becomes @xuckless/pixl-agent: the edit document, its tools and the controls; the brain removed (decision 46, C1)
* **enhance:** a PQ/HLG source through a chain of PixlRgb model steps stays HDR (F7, decision 46)
* **eval:** restore_compare scores a checkpoint trained on another pool when none of its training scenes is held out in --pool (--trained-pool): enhance-02 on enhance-01's samples
* **schema:** advisory hints on every field a person moves (x-pixl: unit, identity, typical range, step), from Playroom's sliders or the doc comment; never a refusal (decision 46, C2)
* **training:** pixl enhance fine-tune recipe (F2, F7; decision 46) — a 512² pool stitched from neighbouring patches, HEIC/AVIF pairs mirrored out to it, HDR gain-map files, measured phone noise from SIDD Small, enhance-02.toml


### Bug Fixes

* **agent-eval:** a task that cannot run is a failed task on the record, never the end of the run (t064's Sony ILCE-1M2 ARW refused by raw decode stopped the full pass at 63 tasks)
* **agent:** a RAW's denoise is PIXL's learned demosaic (demosaic and denoise in one, told the measured noise), PMRID only when the host lacks it; describe_photo says how a RAW develops
* **agent:** scopes with a spec naming no scope asks the engine for none — the engine refuses an empty spec, so the tool failed on any host that wants the numbers without grids
* **agent:** upscale is the enhance chain's Upscale step, not the request's upscaler — Resampler::Ai refuses a grade beside it, so an upscaled edit never rendered


### Refactoring

* **agent:** the unused edit code leaves (decision 47): requestPatch, buildProposal, planSeries, EDITS, LEVEL and the offsets

## 0.21.0 (2026-10-15)


### ⚠ BREAKING CHANGES

* **masks:** ConvertRequest has a new required field, mask_planes (Rust struct literals add `mask_planes: Vec::new()`; Node passes planes as the optional convert() option maskPlanes, the JSON is unchanged). MaskShape has a new variant, Strokes, which exhaustive matches must handle.
* **raw:** decode_reduce together with gain_map Apply is now InvalidRequest (field decode_reduce); RawPreview.decodable/reducible can be false where they were true (a preview EmbeddedPreview passes over, a lossless JPEG preview).
* **inspect:** `Inspect` is no longer `Copy` and has three new variants (`QualifierKey`, `GamutWarning`, `Beside`); `ConvertReport` gains `beside`; `grade_run::run` takes `Option<grade_run::Probe>`. GradeInput requests that set `pixel.channels` now get the channels they ask for (RGBA for Some(4) on an RGB source, RGB for Some(3) on an RGBA one); a mask inspection under a non-Preserve policy renders where it was refused by `color`.
* ModelSession::load(model) is now ModelSession::load(model, cancel: Option<Arc<CancelToken>>); pass None for the old behaviour. No request or report JSON changes; Node is additive.
* **ai:** ExecutionProvider is no longer Copy, and its CoreMl variant has a new field `cache` (Rust literals need `cache: None`; JSON may omit it). SegmentRequest has a new field `region` (Rust literals need `region: None`); SegmentReport gains `shown` and `shown_in_plane`, and the benchmark CaseReport `coreml_cache`.
* **grade:** Grain takes two required fields, `response` and `chroma`. A 0.20.0 grain is `response: "Midtones", chroma: { amount: 0, size: 1 }`, which writes the same bytes. GradeOp gains three variants (an exhaustive Rust match needs arms).
* **grade:** ConvertRequest has a new required field, hold_refines (bool); every request (Rust literals, JSON, saved presets) must state it, false for today's behaviour.
* **raw:** green's noise line for red and blue, the noise read by itself, a region of a model develop runs only its windows (E64, E65, E66)
* **raw:** ConvertRequest gains decode_reduce and SourceInfo gains raw_previews; a Rust literal of either must name it (None / Vec::new()). JSON and Node are additive: a missing decode_reduce reads as None and a stored SourceInfo without raw_previews reads back empty.
* **raster:** a raster PIXL cannot read (non-PNG bytes given as Png/PngBytes, a cut-short PNG/TIFF/JXL, an animated or 16-bit-float JXL) is now InvalidRequest naming `<field>.<Variant>`, not Decode/Unsupported.
* **grade:** ParametricCurve has a required `reach` field; a request or preset without it is refused when read. Add "reach": "HalfGap" to keep today's bytes. Rust: Curves literals gain hue_vs_luma and saturation_vs_saturation; GradeOp has two new variants.

### Features

* **ai:** a CoreML compile cache keyed by the verified sha256 (OBS-4), a region on segment (OBS-6)
* **analyze:** exact scopes on stated grids — waveform, parade, vectorscope, u'v' density (E76)
* cancel inside a model tile and LibRaw's unpack, pull-only progress on the token, a cancellable model load (E6, E68, OBS-5)
* **dng:** lossless JPEG XL tiles for Encode::Dng, interleaved storage read back (E46)
* **enhance:** a float file goes through a chain of PixlRgb model steps (E70)
* **grade:** a masked layer runs over its mask's support (E37)
* **grade:** Dehaze without its frame-sized planes, the same bits; VignetteStyle::ColorPriority (E24 a, b)
* **grade:** halation, bloom, film grain's colour and tone response, density (E41-E44)
* **grade:** hold a mask's whole-frame refine plane for 1:1 regions (E62)
* **grade:** hue vs luma, sat vs sat, LumaPrimary, GainBalance and a required ParametricCurve reach (E71, E72, E78, E75, E19)
* **grade:** log grading spaces (ACEScct, DaVinci Intermediate, PixlLog) and LogWheels (E73, E74)
* **inspect:** a qualifier's key, mask planes under any colour policy, a plane beside the picture, the gamut warning; GradeInput honours pixel.channels
* **masks:** brush strokes as vectors (E36) and prepared raster planes (E37)
* **node:** buildInfo() names the commit and the kind of build (E69); the CoreML cache and segment's region in the typings
* **raster:** RasterRef reads TIFF and JPEG XL (Tiff, TiffBytes, Jxl, JxlBytes) through one reader
* **raw:** DNG camera profiles, read_camera_profile and CameraColour::Dcp (E21)
* **raw:** green's noise line for red and blue, the noise read by itself, a region of a model develop runs only its windows (E64, E65, E66)
* **raw:** probe lists a RAW's previews; decode_reduce decodes a JPEG or a RAW's JPEG preview at 1/2, 1/4, 1/8 (OBS-1)


### Bug Fixes

* **0.21:** the end run's batch — smoothing's near-zero rule spares a signed input, GradeInput refuses a grey source by inspect, the node typings regenerated, eleven test fixtures
* **0.21:** the re-run's four — the hdr key in the linear working space, a segment region within a few 16-bit steps of its crop, hold_refines in the node tests' requests, rustfmt
* **ai,node:** the CoreML cache's fields before the runtime loads; dirty follows the addon's sources (review of wp15)
* **analyze:** scopes refused from the plan, bounded density runs, waveform summed in place (E76 review)
* **cancel:** a pre-cancelled unpack stops deterministically, the enhance cancel test asserts no clock, a mis-planned step fails a debug build (wp01 review)
* **dng:** JPEG XL tiles' CLI interleave defaults to 1, the unverified layout stated, refusals tested (E46 review)
* **grade:** log spaces hold a grey image; log refusals named by place; tests for every log refusal and use (E73, E74)
* **grade:** the held refine's review: raster pixels in its key, refined-only identity heal, reach by held, more tests (E60, E62)
* **inspect:** only the group holding a wanted key runs whole; a proof's profile checked before the read; review tests
* **int:** the combined tree builds — new fields in every literal, the cancel on LibRaw's unpack, the held SDR reach, cargo fmt
* **int:** types.d.ts declares RasterRef once — wp07's narrow PNG-only RasterRef dropped, wp12's widened one kept
* **jxl:** libjxl's effort-1 lossless encoder is refused on 16-bit grey (it corrupts the heap); a DNG's JPEG XL effort is 2–9
* **masks:** a cropped layer's guard step runs over its rectangle; review follow-ups (E37)
* **raster:** an unreadable raster is refused by its variant; a TIFF raster's header read once, limits first; a RAW container's TIFF refused
* **raw:** probe reads a JPEG preview's header in place and judges previews as EmbeddedPreview does; decode_reduce refused with an applied gain map (OBS-1)
* **retouch:** a heal whose refine selects nothing is an identity step (E60)
* **smoothing:** a pixel near zero takes its change as remainder, and the smoothed gain is held in its footprint's range (E63, E53)

## 0.20.0 (2026-10-14)


### ⚠ BREAKING CHANGES

* **ai:** what the model-encoding break touches: the schema, the docs, the 0.20.0 migration note (Pass 137, H2)
* **ai:** a graph states the space it reads, and the engine holds a request to it (Pass 137, H2)
* **ai:** DemosaicModel.encoding, required: MosaicEncoding { Demosaicnet, Curve { encoding } } (Pass 137, H2)
* **ai:** ModelSpace::PixlRgb { encoding: ModelEncoding::Log { gain, peak } }, a model's stated input curve (Pass 137, H2)

### Features

* **ai:** a graph states the space it reads, and the engine holds a request to it (Pass 137, H2)
* **ai:** DemosaicModel.encoding, required: MosaicEncoding { Demosaicnet, Curve { encoding } } (Pass 137, H2)
* **ai:** ModelSpace::PixlRgb { encoding: ModelEncoding::Log { gain, peak } }, a model's stated input curve (Pass 137, H2)
* **ai:** the log curve has its slope, held by the vectors both languages test (Pass 138)
* **ai:** what the model-encoding break touches: the schema, the docs, the 0.20.0 migration note (Pass 137, H2)
* **eval:** a frame's noise for a demosaic told it, fitted outside the engine for X-Trans; Scene's denoise as a candidate; raw-noise on the training split's scenes by hand (Pass 140)
* **eval:** demosaic-truth scores an X-Trans demosaic on the Bayer bodies' patches too (Pass 139)
* **eval:** demosaic-truth with a stated noise added to each made mosaic, by hand (--truth-noise k,sigma2): where a demosaic told the noise overtakes one that is not
* **eval:** picture --enhance, a denoiser of pictures after the develop, in two converts (Pass 142)
* **eval:** suite demosaic-truth, true colour on real sensors (Pass 133, E1)
* **eval:** the raw-noise and cost suites, and the like-for-like rows (Pass 133, E1)
* **models:** pixl-demosaic-v1-bayer, pixl-demosaic-v1-xtrans and pixl-enhance-v1 in the roster (R1, R2) — Apache-2.0, copyright xuckless and PIXL; pixl-enhance-v1's three levels are the only values its $host keys take
* **raw:** a learned demosaic is told the noise, DemosaicModel.noise (Pass 138)
* **raw:** MosaicNoise::Measured reads an X-Trans mosaic, from green's 2 × 2 blocks (Pass 143, part 1)
* **raw:** MosaicNoise::Measured reads the read-noise floor from the frame's darkest tiles (Pass 143, part 2)
* **raw:** MosaicNoise::MeasuredFloor states the floored reading; Measured is its old reading to the bit (Pass 143, part 2)
* **tools:** the dev kit's two demosaic models state MeasuredFloor, the reading they were scored with (Pass 143, part 2)
* **training:** a demosaic checkpoint exports as the engine reads it, and the round trip (Pass 138)
* **training:** a restore run exports as one enhance step of the engine, held to PyTorch through convert (pixl enhance, N2)
* **training:** a run's recorded config is read with the keys added since, as it ran (config.ADDED_KEYS)
* **training:** a scene frame's brightest values are placed, not gained: task.scene.peak and peak_share replace gain and gain_share
* **training:** D6 — the demosaic truth cutter (Pass 136); decisions 12–15 (the split, the encoding, averaging off, questions as multiple choice)
* **training:** enhance-01 reads the stored HEIC and AVIF pairs (a tenth of its samples, the switch drawn); the short configs read none
* **training:** pixl enhance before its run (N1b): the residual over the picture planes, scene frames above white, a file's primaries per sample, the sRGB twin, and N6's short-run configs
* **training:** restore runs in different encodings scored in one place (eval/restore_compare.py)
* **training:** restore runs scored like for like against the models they replace, with a gradient test and sheets for the eye (eval/restore_compare.py)
* **training:** run.init, a run that starts from another run's weights
* **training:** task.file.depth_shares, a made file's values rounded to 8 bits, 16 bits or not at all
* **training:** task.jpeg.aligned_share, the JPEG samples whose first save's block grid starts at the picture's corner
* **training:** the damage pixl enhance's samples are made of (N1): blur in linear light, noise as a camera makes it, a noise reduction's softness, halos, a tone curve and JPEG in libjpeg's own integers
* **training:** the demosaic task works as a camera does — exposure, noise before the white balance, the noise told to the model, the log curve; the teacher's config
* **training:** the Kodak gate check; the trainer's curve keeps a negative zero and holds the peak as the engine's does; item 9's wording in CLAUDE.md; H2 recorded as done
* **training:** the reference net packs its input (model.pack) — a Bayer cell read as four planes at half size, unpacked by the last layer; rank 4 throughout
* **training:** the restore task (N1): file-like and scene-like samples, a told switch (nested, flags, blind), clean in and clean out, stored pairs from a second pool
* **training:** the smooth sheets show the error too (eval/restore_compare.py)
* **training:** the stored codec pairs' builder (N11): tiles rendered as a file holds them, HEIC by the Mac's encoder and AVIF by the engine, both decoded by the engine, packed row for row beside their truth
* **training:** the teacher on held-out real-sensor patches (eval/truth_check.py); T2's figures at step 45,000
* **training:** the trainer core, pixltrain (Pass 132, H1): config, pool reader, tasks, reference net, loop, checkpoints, MLflow, ONNX export, the image and its tests
* **training:** X-Trans is fed as three colour planes and folds 3 x 3; the held-out evaluation crops to the model's stride; the X-Trans teacher's config; a pool copy without one source


### Bug Fixes

* **fuzz:** fuzz/Cargo.lock's pixl-engine at 0.19.2 (the end run's pins); R6 done
* **models:** a package's NOTICE omits 'at &lt;commit&gt;' when the roster states none (PIXL's own models wrote 'at undefined') and names the weights' source when it does; R3 goes before R7's merge
* **tools:** the dev kit lists and copies no dotfile (a file browser's .DS_Store in the synced folder)
* **training:** the added-keys table names dev's commits; docs: the grid-aligned twin (worth at most 0.12 dB, so not what holds JPEG back) and the new keys

## 0.19.2 (2026-10-11)


### ⚠ BREAKING CHANGES

* migration: grade_device and cpu_arena required, mask edge fields, Refine and ToneBase are enums, pixl-auto's brain and phrases.
* **held:** held measurements — Dehaze's light and Denoise's noise kept by the caller and carried by a later request; a region of either is the full render, cut (Pass 116e, part 1)
* **grade:** ToneBase is an enum; a 0.19 base `{radius, epsilon}` is now `{"Guided": {radius, epsilon}}`, refusals name the method (`….base.Guided.radius`).
* **mask:** the retouch step structs, HealSourceRequest and SegmentRequest each take a new `refine` field (None is the old behaviour).
* **mask:** MaskComponent requires smooth, contrast and shift (0 is 0.19's behaviour); Mask requires edge (null is 0.19's); Refine has no contract (contract: c becomes shift: −c, with round corners where the square made square ones); MaskReport has edge.
* **ai:** SessionSpec.cpu_arena, and a dropped session gives its memory back (Pass 130)
* **color:** bytes change where a hue step's (or the gamma's) input has a negative channel, including a negative the op made itself before the step (Primary's saturation or contrast, the saturation curve); a pixel that never goes below 0 is bit-identical. `GradeReport::clamped_samples` no longer counts these steps.
* **auto:** pixl-auto's auto() requires judge (true or false) and edits ('none' | 'brain'), and select() requires judge; the default flow asks the brain for names, not edits. A brain implements name(); LocalServerBrain's max_tokens needs name; toolSchemas takes (planSchema, nameSchema). A new status, unconfirmed, holds its edits. BARS is per kind (BARS.thing, BARS.stuff).
* **color:** unsmoothed Vibrance and HslBands no longer clamp their input at 0. Both decide on the pixel's in-gamut colour; Vibrance scales the signed sample about its luma, HslBands adds the part below 0 back scaled by the band's luminance gain (a hue or saturation change does not rotate the out-of-gamut part). Bytes change only at pixels with a negative input (the tree: 9 108 bytes of an 8-bit Vibrance + Tone render; HslBands changes float output only), and `GradeReport::clamped_samples` drops by the samples they used to floor. pitfalls item 81, sanity-audit C26/C27.

### Features

* 0.19.2 — Phase A of 0.20.0: the GPU grade path, mask edges and refine methods, the local-Laplacian Tone base, held measurements, pixl-auto without a brain
* **ai:** SessionSpec.cpu_arena, and a dropped session gives its memory back (Pass 130)
* **auto:** B1's bars and keep table; a disagreement is unconfirmed
* **auto:** no brain by default — auto() finds the named planes the photo holds, the subject plane and the typed phrases (Pass 115b)
* **auto:** the brain names, code routes; agreement checks every mask
* **gpu:** ConvertRequest.grade_device, required; GpuSession's surface in every build (Pass 116a)
* **gpu:** Dehaze on the GPU — the light held, or measured on the CPU from a readback of the op's input; box means the CPU's exactly, by integer sums in three u32 limbs (Pass 116e, part 2)
* **gpu:** GpuFrame, the grade's input on a GPU; Source/InputFormat::GpuFrame; Inspect::GradeInput (Pass 116b)
* **gpu:** the grade on the GPU — a GpuFrame graded on its device, read back as f32 into the CPU's tail (Pass 116c)
* **gpu:** the master's guard on the GPU — the colours marked, a pushed-out pixel pulled back after every stage, decided in double-single (Pass 116d, first part)
* **gpu:** Tone's local Laplacian base on the GPU — the CPU's pyramid transcribed into f32 kernels, the luma's range read back mid-render as ordered bits, the levels planned from it as on the CPU (Pass 118b)
* **grade:** Tone's base is a method — the guided filter or a local Laplacian, the CPU reference for 118b (Pass 118a)
* **held:** held measurements — Dehaze's light and Denoise's noise kept by the caller and carried by a later request; a region of either is the full render, cut (Pass 116e, part 1)
* **mask:** a refine wherever a mask enters — retouch holes, the eye steps' pupils, the heal-source ring and segment's planes (Pass 127b)
* **mask:** Photoshop-style mask edges — smooth, contrast, shift edge, and the whole mask's edge
* **mask:** Refine is a method — Guided by the luminance or the colour, EdgeSnap, BilateralSolver, Matting (Pass 127)
* **node:** held measurements in the binding — HeldMeasurements, convert's and regionReach's held, the caller's own object handed back (Pass 116f2)
* **node:** the GPU in the Node binding — openGpuSession, uploadGpuFrame, convert's gpu and frame (Pass 116f)
* **region:** a region states its reach — RegionReport.reach and short_by, region_reach before the render; a masked group's crop pads by its ops' reaches added


### Bug Fixes

* **auto:** a thing's area guard back to 0.0005; "grassy" and "t-shirt" route
* **auto:** llama-server runs with reasoning off; a failed brain call never aborts a photo
* **color:** hue shifts and hue curves no longer clamp, Primary's gamma passes negatives (Pass 126b)
* **color:** smoothed ops keep negative samples, Vibrance and HslBands no longer clamp (Pass 126)
* **docs:** the crate example's ConvertRequest states grade_device and held (E0063 in the end run's doctests)
* **gpu:** the guard's double-single survives Metal's fast math — every intermediate of an error-free sum through the opaque word; the pull's edges made in f64; diagnostics (Pass 116d)
* **gpu:** the guard's pull takes the nearest edge line ahead — no segment test, which fast math failed at a corner (Pass 116d)
* **gpu:** the refusal of an op without a kernel names this release, not a pass already landed; plan_grade's comment lists what the GPU runs and refuses now (the guard, Dehaze, the local-Laplacian base)
* **node:** ToneBase typed as the method it is since Pass 118a — { Guided } or { LocalLaplacian }, no longer 0.19's bare { radius, epsilon }
* **region:** the review of Pass 129 — a region's Denoise runs the frame's levels; denoise::window counts the key's box; the reach batteries widened
* **region:** the SDR look gets its context — a region renders the look's reach around itself, and is the full render cut (Pass 131)


### Performance

* **cms:** 8-bit egress into an embedded matrix-shaper by step points (Pass 124b, P2)
* **cms:** the model's sRGB ingest through the guarded direct move (Pass 124b, P3)
* **cms:** the small-buffer thresholds from S2's crossover (Pass 124b)
* **demosaic:** AHD's median refinement on integer keys, with an interior fast path (Pass 124, P4)
* **encode:** the pixels sink converts in runs at the request's threads (Pass 124, P5)
* **gpu:** a segment binds once — the steps' words through one dynamic-offset binding, one bind group and one compute pass per segment instead of one each per step (Pass 118c)
* **gpu:** Dehaze's box means as running sums and a parallel division, its patch minimum by van Herk's blocks — the same exact results, the costly parts in parallel (Pass 116e2b)
* **mask_measure:** the serial passes run in runs of rows (Pass 124, P6)
* **master:** an inside pixel's reach returns before its path is made (Pass 124, P1)


### Refactoring

* **gpu:** a render runs a program — each dispatch sized by its words[0], a grade's scratch (planes, words), pauses that read back and plan what follows, eight spare counters (118b and 116e2's shared part)

## 0.19.1 (2026-10-08)


### Bug Fixes

* **models:** SAM 3 and EfficientSAM3 hosted on Hugging Face (PIXL's exports, pinned commits); SAM 3's roster files the float16-storage encoders (1.1.0); SAM 3 the phrase model, EfficientSAM3 the lighter alternative; fetch.sh fetches both opt-in, never in CI

## 0.19.0 (2026-10-08)


### ⚠ BREAKING CHANGES

* migration: SessionSpec.dimensions and intra_op_spinning, RawMode::Scene's mosaic_denoise and demosaic, PlaneName.indices, Tone.base, RawResolution::Binned, and the host rules HR-0.19-*.

### Features

* 0.19.0 — automation (Goal 4): the RAW workers (PMRID mosaic denoise, the learned demosaic, AHD, Highlights::Diffused, binned proxies), named masks and faces, measure_mask with analyze's focus and phash, @xuckless/pixl-auto, and safe shutdown (atomic sink writes, ONNX Runtime spinning stated)


### Bug Fixes

* **auto:** pixl-auto at the workspace's version (0.18.0) and its engine peer named @xuckless/pixl-engine (the package that exists); release-please and check-versions follow

## 0.18.0 (2026-10-07)


### ⚠ BREAKING CHANGES

* **models:** retire Real-ESRGAN x2plus; every retired model kept as a distillation teacher
* **models:** MI-GAN replaces LaMa as the shipped inpainter

### Features

* **94a:** Dehaze smooths chroma only, every other op both (smoothing::Parts); calibration so far and the swimmer finding
* **94a:** the chroma remainder guided by the input's chromaticity; run 1b's sweep (T2 changed after run 1's data)
* **94b:** Develop's highlight knee (monotone in every channel, C1 at 0.8, below 1) replaces the hard switch at max 1; unit tests K1–K4 and the cross-channel check; run P1 (calibrate); raw.md
* **94b:** option B — Develop's per-channel knee at τ 1.8; the calibrate variants (0.17.0's rule, ratio, rebuilt) and Develop's Blend/Opposed hook removed (record at e457faf, 3b4b9a1); cross-channel drop held at 0; tests/develop_knee.rs by hand (K5 ≤ 0.05%, K6); raw.md's trade-off
* **94d:** Dehaze v2 replaces v1 (neutral-light transmission at ε 1e-2, recovery about the local mean, held in the input's range); a smoothed dehaze is held too; the calibrate knobs go
* **94d:** Dehaze's recipe (v1 shipped; calibrate-only switches for v2's candidates); run D0
* **98:** per-op checks ship (S1: 1.5–1.9% at 24 MP against 3%); the stage-only mode and its calibrate switch removed; a check after each layer composite
* **98:** src/sanity.rs — the checks between stages (finite, alpha, length; first bad sample by run order), PixlError::Invariant, ConvertReport::checks (check_us); hooks in run_float, run_frame, the egresses (before final_guard and quantise), the F32 output and a made gain map; per-op checks in the grade (run_checked); S1's cost test
* **98:** the grade fuzz target — any grade JSON on a small float frame of awkward values, SDR or master: every written sample a number, or a refusal; seeds in fuzz/grade-seeds/ (tests/sanity.rs reads them), fuzz/targets, seeds.sh, README; layout.md
* **denoise:** a band's sigma never above the finer band's, both reported (Pass 94c)
* **denoise:** noise read per brightness, each plane keyed by its own signal (Pass 94c)
* **denoise:** reach as a fraction of the shorter side, noise measured per band (Pass 94c)
* **denoise:** separable noise, amplitude per brightness times one shape across bands (Pass 94c)
* **master:** Ceiling::Display, LinearDisplayP3 and Master.float (Pass 96)
* **master:** the SDR companion (Pass 96, E50)
* **models:** EfficientSAM3 S0, both decoders' slots and SAM 3's fp16 pair pinned; checks on a real picture (Pass 93)
* **models:** MI-GAN replaces LaMa as the shipped inpainter
* **models:** on-demand models, BiRefNet lite, EfficientSAM3 and SAM 3, downloads never packages (Pass 95a)
* **models:** retire Real-ESRGAN x2plus; every retired model kept as a distillation teacher
* **models:** SPAN ×4 and Depth Anything V2 Small ship; SPAN measured by SSIM too (Pass 95a)
* **models:** x4v3 stays beside SPAN; the ×2 strips and SPAN ×4 then ↓2 in the upscale case (Pass 95a)
* **segment:** PlaneQuantity, stated on each output and echoed on its planes; Depth Anything against Middlebury (Pass 95a)


### Bug Fixes

* **0.18:** the end run's known failures — three tests read past 94b's knee (the linear DNG round trip below the knee, the OpcodeList3 position ramp below 0.7, Scene against Develop below the knee's code), effects' dehaze v2 line, placeholder_cfa through an infallible Cfa::one_cell (no expect outside tests)
* **0.18:** the end run's two script-side failures — the binding's smoke test sends Master's float and companion (required since Pass 96), the models job runs npm test in bindings/models
* **94a:** R4's table line names B1b's verdict
* **94a:** the literals the field script garbled or missed; Plan public (checked)
* **94b:** the knee written about the max (its output is the shoulder's exactly); monotone asserts allow f32 rounding (4 ulp); P1 asks metadata.icc for Encode::Pixels
* **94d:** D0's two compile slips; the calibrate feature's comment names Dehaze
* **94d:** D3 recovers onto the chroma-raised mean, subtracting M itself; the clouds' chroma printed
* **94d:** ring_distance ungated for the v2 trial; clippy 1.95 clean with calibrate (doc list breaks, a range loop; Pass 96's ceiling check through partial_cmp, NaN still refused)
* **98:** a kernel's alpha held in 0..=1 after the warp and the float resample (the alpha check found 1.0000001 in analyze's lens tests); the sanity tests' expectations (+∞, an F32 output's check is `output`)
* **98:** clippy as CI runs it — negated float comparisons written with is_nan, is_multiple_of, the denoise allow restored, the cost test's type and format
* **98:** every resampled alpha held in 0..=1 after the colour is unpremultiplied by it (resize, the float resample, the companion, an upscale step's Resample alpha); resize::resize_alpha and clamp_alpha
* **98:** files hold numbers — float TIFF/JXL/DNG rasters, a cache's frame and nits, a JXL intensity_target, DNG levels and every delta row/column (check_levels before normalise and before the DNG writer scales), a JPEG step of 0, embedding tensors; Develop's matrix and both multipliers refused when not finite; McCamy at its epicentre; EXIF rationals that would saturate left out
* **98:** gain maps read within ±64 stops (Apple's too), the writer's gamma within ISO's range; checks name the grade field (op: Option&lt;String&gt;), a check after a smoothed op and a masked group; NaN-aware lens folds, upright angles, camera-plane inverse; unpremultiply floored at 1/65535; lateral CA NaN scores 0 and a non-finite fit refused; analyze refuses a non-finite frame; smoothing ℓ held ±64 stops and ε floored 1e-8; dehaze's dark luminance does nothing, t at its floor counted; the denoise key held ±2^14 (counted, 1e12 test); refine y floored; curve points/splits ≥ 1e-6 apart; HLG γ ≥ 0.5; yd floor; the guard's after zeroes NaN; LUT domain ≥ 1e-6, ExtendSlope held; F16 past ±65504 refused; ModelStepReport/UpscaleReport.non_finite; Node typings
* **98:** the DNG writer refuses a rational it cannot hold; OpcodeList3 leaves out an opcode whose numbers f32 cannot hold, or a 1×1 area; model answers (frame planes, concept logits and masks, prompt masks and IoU) refused when not finite; the honesty check recorded as a check (output description)
* **cms:** build Little CMS without FP contraction on Apple Silicon (Pass 92a)
* **models:** export_sam3 accepts SAM 3's 22 sam2_convs keys by name and count (Pass 93)
* **models:** export_sam3 compares in a fresh process; checks open ORT without the arena (Pass 93)
* **models:** export_sam3 refuses missing and unexpected keys; EfficientSAM3 EV-M is MobileCLIP-S0 (Pass 93)
* **models:** fp16_storage holds one copy of a model at a time (Pass 93)

## 0.17.0 (2026-10-04)


### ⚠ BREAKING CHANGES

* **models:** the four ids leave the shipped roster; manifest() no longer lists them and path() answers UnknownModel.
* **color:** the master's gain map is full size and never rebuilds past the ceiling (Pass 90)
* **color:** gamut compression v2 leaves bright in-gamut colours alone (Pass 88)
* **color:** the PIXL look, DNG's table engine and v1 proposed (Pass 70)
* **color:** PIXL's gamut compression and the final guard (Pass 80)
* **color:** LinearWorking grades, Scene frames, the master's float output and RawReport::camera_to_rec2020 (now camera_to_working) are in linear PixlRGB; old master caches are refused by the engine version.
* **dng:** LateralCa, FlatField and LateralCaRequest take a required `planes: ChannelPlanes`. ChannelPlanes::Frame keeps 0.16.0's output; Camera is for coefficients made on raw colour (Lensfun's TCA) on a RAW developed by Develop or Scene. The CLI needs --lens-planes with --lens-ca and --flat-field, and --planes on lateral-ca.
* **color:** every master render with highlights above white changes (the flag-off SDR, the base beside a gain map, a held ceiling), and MasterReport::display_tone_map_version is 2. A host that cached renders bumps its recipe version; a master cache holds the master before the tone map and needs nothing.
* **raw:** CameraColour has a new variant, so an exhaustive match on it no longer compiles. SourceInfo has a new field. serde_json is always a dependency.
* **dng:** RawMode::Develop and RawMode::Scene require `dng_opcodes`; `DngOpcodes::APPLY` is what Playroom sends.
* new variants InputFormat::MasterCache,
* **jxl:** a JXL with an enumerated colour encoding now probes as color_source Cicp with has_icc false. Under Preserve its JPEG, TIFF and WebP outputs embed PIXL's profile instead of libjxl's; its PNG, AVIF and JXL outputs carry the code points alone. Conversions from it start from PIXL's profile for the code points.
* **colour:** `ColorPolicy::ToneMap` and `SdrRendition` require `mode` ("PerChannel" is the old output). The master's flag-off render and its HDR ceiling change (display tone map v1), and so do grain, local contrast, the colour wheels and the vignette's highlight protection in any HDR pipeline with headroom.
* **raw:** RawMode::Develop and RawMode::Scene require `colour` (CameraColour::Container is the old behaviour) and RawMode is no longer Copy; RawReport gains colour_path, RawMatrixWeight gains source, SourceInfo gains camera_profile; a DNG with a ForwardMatrix for every colour matrix develops through its forward matrices.
* **gainmap:** GainMapMode::Apply on a legacy-only Apple map gives a different rendition.
* **heif:** a 4:2:0/4:2:2 HEIC or AVIF decodes to other samples (bilinear, centre-sited chroma). HeifInfo and ColorReport gain chroma_siting: Option<ChromaSiting> (Stated or Assumed, a ChromaLocation), and Meta gains it too; struct literals must name it.
* **heif:** libheif is read strictly: a grid's undecodable tile is an error, not green pixels
* **avif:** Encode::Avif requires tiling; HeifInfo has a grid field.
* **avif:** Encode::Avif requires threads and tune; encode.speed 10 is refused.

### Features

* **ai:** laptop model picks as fixtures: PMRID, demosaicnet, BiRefNet lite, Depth Anything V2 Small, SPAN, MI-GAN, EfficientSAM3
* **ai:** SAM 3 concept segmentation, CLIP BPE, NAFNet SIDD and REDS fixtures
* **avif:** the AV1 encoder's threads and tuning are the caller's; speed is 0–9
* **avif:** tiling is the caller's: one coded image, or a grid of tiles
* **ci:** the AVIF interoperability check, a dev-only second reader
* **color:** a perceptual HSL in ICtCp, calibrated per band (Pass 82)
* **colorfit:** colorfit pixlrgb, the candidate primaries (Pass 78)
* **color:** look v2 keeps white, the two-sided tone curve (Pass 84)
* **color:** PIXL's gamut compression and the final guard (Pass 80)
* **color:** PixlRGB, PIXL's own working space (Pass 78)
* **color:** the master's display tone map v2, a half mix of luminance and the largest channel
* **color:** the PIXL look, DNG's table engine and v1 proposed (Pass 70)
* **colour:** the master copies a Display P3 source into 8 bits (Pass 77)
* **colour:** the master, one built-in path with a headroom flag (Pass 75)
* **colour:** tone-map modes, the master's display tone map v1, effects above white (Pass 77)
* **dng:** a DNG's OpcodeList1 and OpcodeList2 run on the mosaic (Pass 60)
* **dng:** OpcodeList3 as a LensCorrection, DNG's WarpFisheye, and the planes lateral CA works in (Pass 61)
* **fuzz:** fuzz every parser, with the C and C++ instrumented (Pass 59)
* **heif:** a subsampled HEIF's colour is made by PIXL from libheif's coded planes
* **limits:** the caller's size cap, checked from every header before a pixel buffer is allocated (Pass 58)
* **models:** retire u2net, SAM 2.1 Small, FBCNN qf and x4v3 fp16w (Pass 91)
* **models:** the pending models exported, pinned and tested; the decoder's exemplar slots (Pass 91)
* **raw:** PIXL's camera database, CameraColour::Pixl (Pass 68)
* **raw:** the camera's colour, the DNG way: a stated profile and the forward-matrix path
* the master cache, one request with two sources (Pass 76)


### Bug Fixes

* a HEIF whose irot/imir libheif applied is reported and written upright
* **avif:** the EXIF item starts at the TIFF header; lossless with tune Iq is refused
* **color:** gamut compression v2 leaves bright in-gamut colours alone (Pass 88)
* **color:** perceptual HSL leaves out-of-cone colours untouched; end-run measurements
* **color:** the look keeps negatives, perceptual HSL −1 is grey, the CLI reads back and refuses, the report says what ran
* **color:** the master's gain map is full size and never rebuilds past the ceiling (Pass 90)
* **color:** the sweep's findings: the look on the copy path, scene from the request, a region's reach, the HueSatMap's order
* **export:** export_sam3.py runs: SAM 3 and EfficientSAM3 EV-M export and match torch (Pass 91)
* **gainmap:** Apple's legacy map is applied as Core Image applies it
* **gainmap:** ISO 21496-1 metadata is written with a denominator per value
* **heif:** libheif is read strictly: a grid's undecodable tile is an error, not green pixels
* **heif:** libheif stays open once PIXL has used it
* **jxl:** a JXL's ICC profile is carried only when the file holds one
* the end run's two failures; its figures recorded
* the JPEG sink writes the EXIF prefix once
* the proving run's failures (node smoke test, fuzz seeds, end-run)
* the review of 70, 82 and SAM 3; the end-run script

## 0.16.1 (2026-10-02)


### Bug Fixes

* a HEIF whose irot/imir libheif applied is reported and written upright
* readable JPEG EXIF, and iPhone HEICs written upright (0.16.1)
* **release:** the publish tells a published model by `npm view <pkg>@<v> version`; libraw-src keeps LibRaw's version
* the JPEG sink writes the EXIF prefix once

## 0.16.0 (2026-10-02)


### ⚠ BREAKING CHANGES

* **lens:** every Distortion literal needs `scale`, every LensCorrection literal `flat_field`.
* **masks:** every MaskComponent literal and preset needs `refine`.
* **grade:** every GradeOp::Lut literal and preset needs out_of_domain.

### Features

* added sam2 model. added model sessions to keep model loaded
* cancel checks inside the denoiser; drop the image crate; load-proof cancel tests (Pass 12, gate 1)
* **cli:** gradient and depth-range mask flags; smoke, Node and README
* **detail:** exact box sums; local contrast region-exact; groups crop by reach
* **enhance:** a region through the enhance chain; channels on a float frame
* **framing:** a region of a framed photo; sdr.grade with a region
* **grade:** a LUT's out_of_domain rule — Clamp, ScaleHeadroom, ExtendSlope
* **lens:** fisheye projections, Distortion.scale, flat-field gain planes
* **masks:** gradient masks and a depth range over a raster
* **masks:** Refine after the feather; Dehaze on a frame-anchored fast guided filter
* pixl_libraw, LibRaw and the shim as their own shared library (Pass 10, gate 1)
* planes at a preview size and cancel tokens on the model calls (Pass 8, gate 1)
* process of replacing rawler, libraw replaces reading, our own
* rawler replacement, own fixtures DNG reading writing all done by
* the RAW requirements Pass 5 left (1); A-illuminant matrices for
* third-party notices for everything shipped; LGPL-3.0 sources beside libheif and libde265 (Pass 12, gate 2)


### Bug Fixes

* changed unfriendly licensced librarys and wrote bindings to lib-sys
* **ci:** pixl_libraw copied from napi's target directory; the fuzzers name the gnu target
* **dng:** a TIFF header with no first directory is refused, not a panic
* **release:** shipped licence texts and the LibRaw tree keep their line endings on Windows (Pass 12, gate 3)
* **release:** the notices read each vcpkg port's own licence and require its LGPL sources (Pass 12, gate 3)

## 0.15.0 (2026-09-30)


### ⚠ BREAKING CHANGES

* ConvertRequest gains enhance, measure, output_sharpen, cancel, sdr, gain_map, lens and retouch; Framing gains transform and outside (a rotated preset must name outside); ConvertReport, LossReport, SourceInfo and SegmentRequest gain fields; GradeOp, MaskShape, Encode and RawMode gain variants. Swift/Kotlin constructors and exhaustive switches change; JSON presets without the new fields still parse.

### Features

* AI enhance chain and models, cancel and measure, HDR masters and gain maps, lens, perspective and retouch

## 0.14.0 (2026-09-28)


### ⚠ BREAKING CHANGES

* HdrWorking and ColorPolicy::Expand gain a required `limit` (JSON presets and Swift/Kotlin; "Clip" keeps 0.13.0's output); Vignette::highlights moved into VignetteStyle::Exposure { highlights }; AnalyzeRequest::hdr is HdrSignal (Swift/Kotlin; JSON unaffected); ConvertRequest::overlays and Curves::refine_saturation are new fields for Swift/Kotlin constructors; Inspect::Headroom and GradeOp::ParametricCurve are new variants; 8-bit PQ/HLG out of a float pass, a Screen-family blend where values exceed 1 and a curve point above 1 outside the stages that allow it are refused; grades with identity-valued ops can differ from 0.13.0 in the last bit.

### Features

* HDR limit and headroom plane, overlays, parametric curve, white-balance eyedropper, bit-exact identities, and the upscaler in the Node binding

## 0.13.0 (2026-09-26)


### ⚠ BREAKING CHANGES

* AnalyzeRequest gains `hdr` (Swift/Kotlin constructors and typed callers must add it; JSON callers are unaffected); an oversize qualifier blur_radius is InvalidRequest at plan time; the Node binding refuses to load an addon whose version differs from package.json.

### Features

* HDR linear analyze, grey grading, region-exact qualifiers, reproducible ICC, and a hardened, faster CI

## 0.12.0 (2026-09-25)


### ⚠ BREAKING CHANGES

* threads, framing, regions, mask inspection and seven new grade ops

### Features

* threads, framing, regions, mask inspection and seven new grade ops


### Bug Fixes

* **release:** ship a loadable macOS arm64 addon and cross-build the x64 one

## 0.11.0 (2026-09-22)


### ⚠ BREAKING CHANGES

* `Grade { stages }` is now `Grade { layers }`, and `GradeReport { stages }` is now `{ layers }`. Existing presets fail to parse by name; wrap the old stages in one layer.

### Features

* masks and layers, and the HEIF matrix that turned RAW pink


### Bug Fixes

* **ci:** a deterministic publish for the Node binding
* **ci:** declare the publish input on the workflow_call path
* **ci:** never cancel a real release build

## 0.10.1 (2026-09-20)


### Bug Fixes

* **ci:** publish when called from release-please

## 0.10.0 (2026-09-20)


### Features

* **node:** Node-API binding, CI and release pipeline
* **node:** Node-API binding, CI and release pipeline


### Bug Fixes

* **ci:** HEVC plugin on Fedora, Windows linker clash, bundler self-reference
* Fixed lossy transcode, can only be done on effort &lt;= 7
