# The request surface, the graph, cancelling, limits and threads

Moved word for word out of CLAUDE.md on 2026-10-05 (the index is [CLAUDE.md](../../CLAUDE.md)); updated for the graph refactor, 2026-12-15. Item numbers ("item 33") refer to [pitfalls.md](pitfalls.md). The graph, its node kinds, lowerings and reports are [graph.md](graph.md).

## The surface

The engine is the graph (`src/graph/`). `convert`
is the one request-shaped call: it probes the source, lowers
`ConvertRequest` to a graph, renders it at `request.threads` under
`request.limits` and `request.cancel`, and writes the file.

```rust
pub fn probe(source: Source) -> Result<SourceInfo, PixlError>;

pub fn convert(request: ConvertRequest)
    -> Result<graph::lower::convert::ConvertGraphReport, PixlError>;

/// The byte-exact transcodes outside the graph (DNG write, JPEG↔JXL repack).
pub fn transcode(request: ConvertRequest) -> Result<TranscodeReport, PixlError>;

pub fn suggest_encode(source: SourceInfo, threads: u32) -> Result<Encode, PixlError>;
pub fn white_balance_from_pixel(rgb: Rgb, space: GradeSpace) -> Result<WhiteBalance, PixlError>;
pub fn lens_frame(lens: LensCorrection, width: u32, height: u32, threads: u32, limits: Option<Limits>) -> Result<LensReport, PixlError>;
pub fn dng_lens_correction(source: SourceInfo, raw: RawMode) -> Result<DngLensSuggestion, PixlError>;
pub fn read_camera_profile(bytes: Vec<u8>) -> Result<DcpProfile, PixlError>;
pub fn framing_crop(framing: Framing, width: u32, height: u32) -> Result<MaskBounds, PixlError>;
pub fn upright_from_lines(lines: Vec<GuideLine>, frame_width: u32, frame_height: u32, focal: f32) -> Result<Transform, PixlError>;
pub fn benchmark(request: BenchmarkRequest) -> Result<BenchmarkReport, PixlError>;
pub fn segment_concept(request: ConceptSegmentRequest) -> Result<ConceptSegmentReport, PixlError>;
pub fn export_lottie(request: LottieExportRequest) -> Result<LottieExportReport, PixlError>;

pub fn import_svg(request: SvgImportRequest, namespace: Uid) -> Result<SvgImportReport, PixlError>;
pub fn layout(scene: &LayoutScene<'_>, root: &LayoutNode, run: &LayoutRun) -> Result<LayoutReport, PixlError>;
pub fn layout_edits(graph: &Graph, resources: &Resources, root: &LayoutNode, canvas: Rect, at: Time, run: &LayoutRun) -> Result<Vec<Edit>, PixlError>;
pub fn expand_canvas_edits(graph: &Graph, old_canvas: [u32; 2], margins: Margins) -> Result<Vec<Edit>, PixlError>;
pub use design::{aspect_margins, detach_instance, instantiate_component, network_edits, network_to_nodes, push_overrides_to_main, reset_overrides, token_edits, token_usage};
pub fn parity(request: RenderRequest, gpu: Placement) -> Result<ParityReport, PixlError>;

// Caller-owned objects:
ModelSession::load(model: ModelRef, cancel: Option<Arc<CancelToken>>) -> Result<Arc<ModelSession>, PixlError>;
ModelSession::client(id: &str, version: &str, runtime: Arc<dyn ModelRuntime>) -> Result<Arc<ModelSession>, PixlError>; // Port A: model-ports.md
PromptEmbedding::from_bytes(bytes: Vec<u8>) -> Result<Arc<PromptEmbedding>, PixlError>;
GpuSession::open(spec: GpuSpec) -> Result<Arc<GpuSession>, PixlError>;
unsafe GpuSession::open_compiled(spec: GpuSpec, compiled: &[u8]) -> Result<Arc<GpuSession>, PixlError>; // `compiled()`'s bytes, kept by the host: graph.md
```

The graph itself is public under `pixl_engine::graph`: `Graph`,
`Node`, `Uid`, `Value`, `render`, `RenderRequest`, `RenderReport`,
`apply_edits`, `Edit`, `RenderCache`, the node payloads under `graph::nodes`,
and the builder lowerings under `graph::lower` (`graph_from_convert_request`,
`graph_from_document`, `graph_from_comp`, `graph_from_timeline`,
`graph_from_psd`/`gif`/`tiff`/`gltf`/`pdf`/`eps`). See [graph.md](graph.md)
for every type, node kind, builder and lowering.

`convert` returns `ConvertGraphReport { written: Written, render: RenderReport }`:

```rust
pub enum Written {
    File { path: String, bytes: u64 }, // Sink::Path: written whole via atomic_write
    Bytes(Vec<u8>),                    // Sink::Bytes
}
pub struct RenderReport {
    pub outputs: Vec<(String, Value)>, // "file", "inspect", "measure", "companion", "beside"
    pub nodes: Vec<NodeReport>,        // evaluation order; per-node timing, rect, cache, detail
    pub checks: Vec<CheckReport>,      // sanity checks that ran
    pub transfers: Vec<Transfer>,      // CPU↔GPU moves, in order
    pub region: Option<RegionReport>,  // with a roi: the nodes that measure what they see
}
```

`Written` and `ConvertGraphReport` live in `graph::lower::convert`.
`RenderReport` and `NodeReport` are in `graph` (re-exported from `graph::render`).
Read the report for what happened (what was written, the node lines and
timings, the inspection/measurement outputs); never assume.

`probe` is how a caller *learns* what a file is (format, geometry, depth,
significant bits, metadata presence, **what it says about its own colour and how
confidently**, EXIF orientation, whether the pixels are a sensor mosaic).
`convert` never sniffs on the caller's behalf: `request.input` names the
decoder, and if the bytes disagree the answer is `FormatMismatch`, not a quiet
reroute. The byte-exact transcodes (DNG write, JPEG↔JXL repack) never decode a
pixel and are `transcode`'s; `convert` refuses them by `encode`.

```rust
convert(ConvertRequest {
    source:    Source::Path("IMG_0042.CR2".into()),   // or Source::Bytes(..)
    sink:      Sink::Path("IMG_0042.jpg".into()),     // or Sink::Bytes -> report.written
    input:     InputFormat::Raw,
    resize:    Resize::None,                          // Exact { width, height } | Scale { factor }
    resampler: Resampler::Lanczos3,                   // Nearest|Bilinear|CatmullRom|Lanczos3|Ai
    pixel:     PixelSpec { depth: Some(Depth::Eight), channels: None },
    encode:    Encode::Jpeg { quality: 92, subsampling: Subsampling::Yuv420, optimize: true, gain_map: None },
    metadata:  MetadataPolicy::preserve_all(),        // exif, icc (+cicp), xmp, iptc
    colour:     ColourPolicy::ConvertTo {
                   to: ColourSpaceRef::Srgb,
                   intent: RenderingIntent::RelativeColorimetric,
                   black_point_compensation: true,
                   gamut: ConvertGamut::Clip,          // or Compress { .. }
               },
    raw:       Some(RawMode::Develop { scaling: true, demosaic: true, white_balance: true,
                                       calibrate: true, srgb_gamma: true, crop: DngCrop::Best,
                                       resolution: RawResolution::Full,
                                       colour: CameraColour::Container,     // or ::Stated(CameraProfile{..})
                                       dng_opcodes: DngOpcodes::APPLY }),   // DNG OpcodeList1/2: Apply | Skip each
    decode_reduce: None,                              // Some(DecodeReduce::Eighth) — JPEG (or RAW JPEG preview) at 1/2, 1/4, 1/8
    upscaler:  None,                                  // refused by the graph lowering: an AI upscale is an `Upscale` enhance step
    grade:     None,                                  // Some(Grade{..}) — see Colour grading
    dither:    Dither::None,                          // or TriangularNoise { seed }
    hdr:       None,                                  // Some(HdrWorking{..}) to grade a PQ/HLG source as HDR
    sdr:       None,                                  // Some(SdrRendition{..}) — the HDR master rendered for an SDR display
    gain_map:  None,                                  // Some(GainMapMode::Base | Apply{..}) — required on a gain-map file
    threads:   8,                                     // caller-named; output identical at any count (src/par.rs)
    limits:    None,                                  // Some(Limits { max_pixels, max_side }) — refused from the header past them
    framing:   None,                                  // Some(Framing{..}) — orientation, straighten, crop
    region:    None,                                  // Some(Region{..}) — a rectangle of the output only, margin 0
    inspect:   None,                                  // Some(Inspect::LayerMask{..}) — a plane instead, or ::Beside{..} with the picture
    overlays:  None,                                  // Some(vec![Overlay{..}]) — a watermark, after the resize
    enhance:   None,                                  // Some(vec![EnhanceStep::JpegReconstruct{..}]) — before the grade
    lens:      None,                                  // Some(LensCorrection{..}) — distortion, lateral CA, vignetting
    retouch:   None,                                  // Some(Retouch{..}) — clone, heal, red/pet eye, after the lens
    output_sharpen: None,                             // Some(OutputSharpen{..}) — Sharpen at the output size
    measure:   None,                                  // Some(Measure{..}) — the `measure` output's ImageStats
    cancel:    None,                                  // Some(CancelToken::new()) — cancel() from any thread stops it
    sessions:  Vec::new(),                            // caller-owned ModelSessions, matched exactly by ModelRef; a client model's is required
})?;
```

`ConvertRequest` is the one request-shaped builder type kept for `convert`;
`graph_from_convert_request` lowers it over the `SourceInfo` `probe` returns
([graph.md](graph.md#the-convert-pipeline-nodespipeline-lowerconvertrs)). The
graph's pipeline images are always linear PixlRGB, alpha in its own plane;
there is no separate encoded-resample mode: `Resample` always resamples in
linear light with alpha premultiplied. `Resize::Scale` scales the framed
extent (planned where it is applied), so it runs after framing or a lens.
The graph refuses fields it does not
lower by name (a region's `margin`, `upscaler`/`Resampler::Ai`, a masked or
blended `sdr.grade` layer, a
`pixel.channels` reducing a colour source to grey (a grey source asked
for in colour is expanded, three equal channels, by a `Channels` step),
`Inspect::Beside` at a depth other than F32). `Documents`, `Comps` and `Timelines` lower through their own
builders into the same graph.

The calls that touch image bytes are `probe`, `convert`, `transcode`, and a
graph render with any source node, `ImageAnalysis`, `Measure`, `MaskMeasure`,
`RawNoise` or `PromptSegment`; `benchmark` runs the caller's models on
synthetic input; `segment_concept` runs on a caller's embedding. Several calls
touch no image bytes: `suggest_encode`, `white_balance_from_pixel`, `lens_frame`,
`framing_crop`, `upright_from_lines`, `dng_lens_correction`, `read_camera_profile`,
`import_svg`, `export_lottie`, `layout`, `layout_edits`, `expand_canvas_edits`,
the `design` edit builders and `parity`. `read_camera_profile` reads the `.dcp`
bytes it is handed into the `DcpProfile` a request states ([raw.md](raw.md#dng-camera-profiles-srcrawdcprs)).
`segment_concept` runs a concept segmenter on an embedding. All are synchronous.
Four objects outlive a call, and all are the caller's: a `ModelSession`, a
`PromptEmbedding` (from an `ImageAnalysis::PromptEmbedding` or
`PromptEmbedding::from_bytes`), a `GpuSession`, and a `GpuFrame` uploaded to
one. The engine keeps nothing between calls; **nothing the caller did not
create persists**. Every request type is a plain record or enum — no generics,
no lifetimes, no `Default` and no `Auto` variant anywhere. Every request, grade
and report type derives serde, so a grade and its request cross JSON directly;
there are no separate preset helper functions.

## Contracts

**Threads are the caller's.** `ConvertRequest::threads` and
`RenderRequest::threads` (`1..=1024`) say how many scoped threads the pixel
work may use; `src/par.rs` cuts buffers into that many contiguous runs of whole
pixels or rows (no pool, no cache), and **the output is bit-identical whatever
the count** — per-element arithmetic never changes, and float reductions use a
fixed chunking independent of the thread count. Encoders keep their own
`threads` inside `encode`. `RenderRequest::threads` reaches every node's
`EvalCx`; no node owns a pool. A caller's `Threads::Pool` runs the work that
is handed the `Threads` value; a helper still on a worker count (many graph
nodes, `Resample` among them) spawns that many scoped threads instead.

**A `Sink::Path` is written whole or not at all** (`src/atomic_write.rs`; `write_encoded_file` is the one path). The bytes go to
`.<name>.pixl-<pid>-<n>.tmp` in the target's directory (same filesystem;
`create_new`, so nothing is clobbered; a long `<name>` is cut so the temp fits
255 bytes; over an existing file it is created no more open than that file), are flushed to the disk (`sync_all`, so
a power cut after the rename never leaves an empty file; no directory fsync),
and the temp is renamed over the target. Any error after the temp exists
removes it, and nothing is retried. What `std::fs::write` did is kept: a
symbolic link is written through, an existing file's permissions are carried,
and a directory, a read-only file or one that can't be opened for writing is
refused by `Io` naming the path, untouched. A rename makes a new file, so
ownership, extended attributes, ACLs and other hard links to the old file are
not carried. On Windows, `std::fs::rename` (Rust 1.95) replaces an existing file
through `MoveFileExW` or `SetFileInformationByHandle`; a target held open without
`FILE_SHARE_DELETE` fails it with `Io`. A process killed mid-write leaves the
old file whole and at most one stale temp, which the host sweeps by its pattern
(HR-0.19-2). Every path the engine writes for a caller goes
through `atomic_write::write_atomic`.

**Where the grade runs is the render's placement.** A graph render states
`RenderRequest::placement: Placement::{Cpu, Gpu(GpuTarget), PerNode { gpu,
cpu_nodes }}`. A `GpuTarget` holds the caller's `GpuSession` (opened once with
`GpuSession::open(GpuSpec { backend, adapter })`; a backend or adapter that
isn't there is refused by `gpu.backend` or `gpu.adapter`, and without the `gpu`
feature it is `NotImplemented`), the names of outputs left on the device, and the
fast paths its nodes may take (none for the exact picture).
`Placement` governs nodes that output an Image or a Plane, and `EncodeFrame`; every other value is
made on the CPU and its raster inputs read back, each move reported in
`RenderReport::transfers`. A GPU node with no kernel is refused by
`nodes[<uid>]`, never moved to the CPU; an unknown uid in `cpu_nodes` is refused
by `placement.cpu_nodes[i]`. `convert` renders with `Placement::Cpu`; a host
that wants the GPU builds or lowers a graph and calls `render` itself
([graph.md](graph.md#the-gpu-executor-srcgpu-s6)). The CPU is the oracle
(bit-exact, the same at any thread count); the GPU is held to the per-op and
per-graph tolerance table in `gpu::spec::TOLERANCES` and reports its class in
`NodeReport::parity`. Nothing falls back to the CPU.

**The checks after every node** (`src/sanity.rs`;
[sanity-audit.md](sanity-audit.md)). The CPU executor checks after every node,
and the GPU executor checks on the device after every GPU node (and reads the
counters before any readback): the value covers exactly its planned rectangle,
every sample is finite, every alpha and coverage sample lies in `0..=1`, and a
scalar or transform holds numbers; else `Invariant { stage, detail }` naming
`nodes[<uid>]`, and nothing is written. A grade checked inside a `GradeOps` node
also checks after each op. `RenderReport::checks` lists each check that ran, in
order, as a `CheckReport { stage, op, samples, check_us }`:
- `stage`: the node's field (`nodes[<uid>]`) or `grade` for a grade op check;
  `op`: the grade field just checked (`grade.layers[L].stages[S].ops[O]`, a
  masked group's `….ops[2].ops[0]`, the SDR rendition's `sdr.grade.…`, a
  layer's composite `grade.layers[L]`), `None` outside the grade. The same text
  leads an `Invariant`'s detail.
- `samples`: the samples looked at (colour and alpha).
- `check_us`: the check's cost in **microseconds**, the one µs field in a report.
  A pointwise grade op is checked a chunk at a time (`grading.md`, "One walk"):
  its figure is then the looking of the thread that looked longest.

**Cancelling** (`src/cancel.rs`). `cancel: Option<Arc<CancelToken>>` on
`ConvertRequest`, `RenderRequest` and `BenchmarkRequest` (and on the payloads
`RawNoiseRequest`, `ConceptSegmentRequest`, etc.) — an `AtomicBool` view, left
out of serde. No global state; a token cancelled before the call stops it
before a byte is read, and stays cancelled. The graph checks its `Cancel<'_>`
view before each node (and counts the check as a progress step when steps are
laid out), inside the pipeline stages (`decode`, `enhance`, `colour`, `encode`
boundaries), before every grade layer and op, the denoiser's bands, planes and
levels, every reconstruction iteration, model step and tile, every measurement
block, and in the model calls (`decode`, `model`, `planes`, `benchmark`
boundaries) — never inside a codec, one relaxed load each, so an uncancelled
call is byte-identical. `PixlError::Cancelled { stage }`; the sink is written
after the last check, so a cancelled call leaves no file and returns no bytes.
**A running model is stopped**: `ai::runtime::run_until_cancelled` gives the
run its own `RunOptions` and a scoped watcher that polls the token every 5 ms
and raises ONNX Runtime's terminate flag (read between graph nodes); without a
token it is plain `session.run`. Every model run goes through it — the enhance
chain's and `Upscale` tiles (`ImageModel`), the RAW denoiser's and learned
demosaic's (`PlanesModel`), a Remove's inpainter (`retouch`) — so a cancel stops
a running tile between graph nodes; a provider that runs the whole graph as one
node (CoreML) finishes the tile first. A cancelled benchmark reports nothing.
- **Inside LibRaw** (E6). With a token, `Handle::unpack` runs LibRaw's unpack
  beside a scoped watcher (5 ms) that calls the shim's `pixl_raw_cancel`
  once the token is set: it raises LibRaw's own cancel flag
  (`setCancelFlag`, read by its decoders between rows: lossless JPEG CR2,
  NEF, ARW, Pentax, Panasonic and the other dcraw decoders; a DNG is
  PIXL's own reader, item 48) and the shim's flag, read by its progress handler
  at unpack's stage boundaries. LibRaw then fails with
  `LIBRAW_CANCELLED_BY_CALLBACK` (no exception crosses, item 45), and
  `raw::unpack` makes any failure after the token is set `Cancelled { stage:
  "decode" }`. CR3's (crx) and Fuji's compressed RAF decoders never read the
  flag and finish first. Without a token it is the plain unpack; the watcher
  touches nothing until the token is set, so the photosites are the same.
- **A model's load** (OBS-5). `ModelSession::load(model, cancel)` and every
  load inside a call (`ai::runtime::build_session`) check the token before
  the runtime is loaded, before the graph is probed, before the session is
  built and after it (a built session is dropped): `Cancelled { stage:
  "load" }` for `ModelSession::load`, the call's stage inside a call. **The
  build itself cannot be stopped**: ONNX Runtime's only stop is the
  `RunOptions` terminate flag, which only a run reads; `CreateSession`
  (reading, optimising and, with CoreML, compiling the graph — minutes for
  SAM 3) takes no flag and runs to its end on the calling thread. PIXL keeps
  nothing running after a call returns, so it does not abandon the build on a
  thread either: the cancelled call returns once the build has finished. A
  host that must stop a compile at once loads in a process it can kill
  (SIGKILL), and avoids repeat compiles with a provider cache.
- **Waiting for a `ModelSession`** (OBS-5). With a token, a call waiting for
  a caller's session tries its lock every 5 ms and looks at the token in
  between (`session::acquire`), so it stops waiting at once; without one it
  blocks on the lock as before. (A polled wait is not first-come: a token's
  call can be overtaken by another that takes the lock.)
- **The acknowledgement** (E6). A call returns only once all its work has
  stopped — every watcher is a scoped thread, nothing is left running — so
  `Cancelled` *is* the acknowledgement that the engine has let go.

**Progress** (`src/cancel.rs`). PIXL decides nothing about progress — no
callback, no event — and **counts** on the caller's token, which the caller
reads when it likes (`CancelToken::progress() -> Progress { done, total }`).
- **What is counted.** Where the engine already loops over steps it lays out
  in advance: each node of a graph render (every `convert` and `render`, so
  those never read `0 / 0`), each window of a model's tiled run (`tiling::run_tiled_part`:
  the enhance chain, AI upscale, the RAW denoiser, the learned demosaic) and
  each band of a RAW develop (`bands::run`). A loop adds its steps to `total`
  before its first (`Cancel::plan`, Release) and one to `done` after each
  (`Cancel::step`, Release); `progress()` reads `done` then `total` (Acquire),
  so `done ≤ total` at every read, from any thread.
- **One total where the engine knows it.** The enhance chain adds every
  step's windows (a region's own, and the alpha's run through a model)
  before the first step runs; the learned demosaic adds the whole kept
  area's windows (`Learned::plan_rows`) after its session is built, and its
  band passes around the model count nothing (`Cancel::quiet`), so its
  progress is exactly its `tiles`. Elsewhere `total` grows as the call
  reaches each stage that loops (a denoiser before a demosaic), so
  `done / total` can step back between stages.
- **Nothing else changes.** Counting is two relaxed-cost atomic adds per
  step; it never touches a sample (bit-identical at any thread count, with
  or without a token). A call that lays out no loop (a byte-exact
  transcode) reads `0 / 0`. A reused
  token keeps adding; make one per call.

**Limits** (`src/limits.rs`). `limits: Option<Limits { max_pixels:
u64, max_side: u32 }>` on `ConvertRequest`, `RenderRequest` (so every graph
render), and payloads that read their own file (`RawNoiseRequest`) is the
largest picture a request may decode or make; `None` checks nothing. Without it
a forged header asks for tens of GB and the OS kills the host.
- **The rule.** Passes when `width × height ≤ max_pixels` (u64, saturating)
  and both sides `≤ max_side`; exactly at a bound passes. A zero bound is
  refused (`limits.max_pixels` / `limits.max_side`).
- **From the header, before a pixel buffer is allocated**: each decoder has a
  capped form (`decode::decode_capped`, `decode_jpeg_capped` …;
  `decode_source` in lib.rs): turbojpeg's header, PNG's IHDR, libheif's handle (the `libheif` feature), WebP's features, TIFF's dimensions, JXL at `BASIC_INFO`, a RAW at
  LibRaw's `raw_width × raw_height` before `unpack`, a DNG's raw directory and
  first strip or tile (`Dng::check_size`), either reader's preview. The
  bitstream copies and a reconstruction are held to it.
- **Every other picture is checked where its size is first known, refused by
  its own field** (`PixlError::TooLarge`; in a graph, `nodes[<uid>]`): `source`;
  `gain_map`; a mask raster or depth map (`grade.layers[i]….Raster.source…`);
  `overlays[i].source…`; `lens.flat_field.plane…`; `resize`; `enhance[i]`;
  `upscaler.scale`; a model's grid (`segmenter.size`, `encoder.size`,
  `retouch.steps[i].model.size`).
- **Not capped, by decision:** a `.cube` LUT — not a picture, and its parser
  already bounds it (`LUT_3D_SIZE` ≤ 64, `LUT_1D_SIZE` ≤ 65 536).
- `None`, a generous cap and a cap at exactly the picture's size write the
  same bytes. `tests/limits.rs`: forged headers refused with peak RSS
  (`VmHWM`) rising under 50 MB.

## The calls that do not touch bytes

Matching a source's own encoding is a decision, so it lives outside `convert`:
`suggest_encode` is pure, reads nothing, is never called by the engine, and
returns an ordinary `Encode` the caller can print, edit or ignore. It works from
the per-format records `probe` fills on `SourceInfo` (`jpeg`, `heif`, `png`,
`webp`, `jxl`, `tiff` — one `Some`, five `None`). Its one rule: match every
parameter that affects the pixels; on those that do not (PNG compression/filter,
JXL effort, JPEG Huffman optimisation, AVIF speed, WebP method) take the smallest
output; never invent a parameter the file does not state.

PNG and TIFF match exactly. JPEG matches when its quantisation tables are the
Annex K tables scaled for some quality, the first component on the luma table
and every other on the chroma one (exact-or-nothing: `JpegInfo::quality`
is `None` otherwise; `turbojpeg` 1.4 cannot write custom tables). Lossless WebP
and JXL match (`JxlInfo::lossless` is `Some(true)` only from
`uses_original_profile`). **HEIC, AVIF, lossy WebP and lossy JXL do not record
their quality**: `Unsupported { operation: "suggest_encode" }` naming the field
to set (`encode.quality` / `encode.distance`), with everything the file *does*
say filled into the literal. A HEIC's literal is `Encode::Avif` (PIXL does not
write HEIC); RAW's refusal points at `Encode::Dng`. An encoding no sink can
write (a 4:1:1 JPEG, a monochrome HEIF, a PackBits TIFF) still probes — the
record's field is `None` and `suggest_encode` names it.

## Measurements and analyses on the graph

The file-reading calls are gone. Measurements are graph nodes whose output is
`Value::Measurement`:

- **`Measure { measure: Measure }`** (image, `weights`? plane → `ImageStats`): the same
  histograms, luma percentiles, clipping fractions, per-channel means,
  grey-world gains (reported, never applied), mean saturation and hue
  histogram; `AnalysisDomain::{Encoded, Linear}`, `TransparentPixels`,
  `stride`, `noise` and `scopes` (`ScopeSpec`). Alpha is never measured.
  `at: Working` with `Linear` takes the image as it stands: linear PixlRGB, its
  range the image's headroom. `at: Output` with `Encoded` takes the values a
  sink would write in the node's `signal`, before they are rounded to its
  depth: a histogram panel's. `ConvertRequest::measure` lowers to either as the
  `measure` output, with the conversion's own signal. A plane on port
  `weights`, on the image's rectangle and `0..=1`, counts each pixel by its
  weight in every statistic (`pixels_measured` is then the sum of the
  weights; the noise estimate takes the tiles with any weight). It is refused
  where it is zero at every measured pixel. Focus, motion blur and look-alike
  measures are `ImageAnalysis`'s (below).
- **`MaskMeasure { threshold, compare, boundary_tolerance, depth }`**
  (mask Plane + optional compare planes + optional depth plane →
  `MaskMeasureReport`): shape, IoU, boundary F-score and depth-edge figures on
  the graph's `Plane` values (0..=1 coverage/weights, not PNG codes).
  `depth: Some` exactly when the depth port has an edge. `src/mask_measure.rs`.
- **`RawNoise { request: RawNoiseRequest }`** (no inputs → `RawNoiseReport`):
  opens the RAW itself, reads the same area a `Scene` develop with that
  `crop` reads, and reports each plane's noise (or `unread` with the reason)
  without developing or denoising. `src/raw_noise.rs`; [raw.md](raw.md).
- **`PromptSegment { request: PromptSegmentRequest }`** (embedding
  Measurement → `PromptSegmentReport`): a prompt segmenter's decoder over the
  embedding an `ImageAnalysis::PromptEmbedding` made.
- **`ImageAnalysis { analysis: ImageAnalysisKind }`** (image →
  `Measurement`): `Segment(SegmentFrame)`, `PromptEmbedding { encoder, guide }`,
  `Faces(FacesFrame)`, `Upright { mode, focal }`, `LateralCa { geometry, model,
  planes }`, `HealSource { shape, feather, refine, score }`. It reads the
  graph's image as the frame the file calls would read once decoded, oriented
  and through the lens: whole, at the origin, SDR (refused by `inputs`
  otherwise); a RAW's camera planes ride on the image and `LateralCa` in
  `ChannelPlanes::Camera` reads them. Model sessions come from
  `Resources::model_sessions`, the render's cancel token and limits are the
  call's.
- **`InspectPlane`** (image → Plane) and **`PlaneImage`** (plane → Image)
  serve `Inspect::{LayerMask, GroupMask, QualifierKey, Headroom, GamutWarning}`
  and `Inspect::Beside`; `GradeProbe` (image → Plane) is the mask/key probe.
  The sink receives the picture and the plane is the `inspect` output, so a
  headroom inspection needs a sink that can carry PQ/HLG.
- **Scopes** (`ScopeSpec { waveform, vectorscope, chromaticity }`,
  the scope module): exact grids of the measured image, at any thread
  count. Waveform (`WaveformSpec { columns, levels, planes }`) bins luma and/or
  channels into column strips; vectorscope (`VectorscopeSpec { size, matrix,
  extent }`) bins Cb/Cr over `−extent..=extent`; chromaticity
  (`ChromaticitySpec { size }`) bins linear u′/v′ over `0..=0.65`, needing
  `Linear`. Every grid is row-major with row 0 at the bottom of its vertical
  axis. The exact refusals and bounds are documented on the types and in
  [graph.md](graph.md#the-convert-pipeline-nodespipeline-lowerconvertrs).

The suggestion and measurement maths lives in `src/upright.rs`,
`src/lateral_ca.rs`, `src/retouch/suggest.rs`, `src/ai/{segment,faces,prompt,
concept}.rs` and the measurement module; the graph nodes call it on the graph's
linear image (or planes). `upright_from_lines`, `white_balance_from_pixel` and
`framing_crop` remain pure free functions.

## The graph, not a decision

Every kind of evaluation is a node kind in
[graph.md](graph.md): the convert pipeline, documents and layer kinds, masks
and planes, comps, timelines, effects, motion, audio, keying, tracking, text,
scenes, multi-still and print. Edits are pure (`apply_edits` with an exact
inverse); history, snapshots, project I/O, the render queue and the playback
clock are the host's. `render` is synchronous, pure in its inputs, and keeps
nothing but what the caller holds in its `RenderCache`, resources and
`CancelToken`. `convert` is the convenience over the whole pipeline: `probe`,
lower, `render`, write.

## Threads

Every request that does pixel work names `threads` (`1..=1024`) — `convert`'s
`threads`, a graph render's `RenderRequest::threads`, and the payload of the
model/analysis calls; the engine owns no pool. `src/par.rs` cuts work into
contiguous runs of whole pixels or rows (`*_min` helpers, `min_rows`) on scoped
threads that end before the call returns. **Output is bit-identical for any
thread count**: the same per-element arithmetic, integer counts summed any way,
float reductions in a fixed chunking, index-seeded dither. A grade is
bit-identical at any thread count; mask rasterisation, the feather, a `Range`
mask's plane and the qualifier's key blur are threaded. `resize_f32` is
threaded by cutting `fast_image_resize`'s two passes the way its arithmetic is
already cut (horizontal in bands of source rows, vertical in bands of output
columns, each band a call with the whole-image coefficients; every sample one
`f64` sum in tap order, no FMA), colour only, bit-identical to the single call
(`resize_f32_in_bands_is_the_single_call_bit_for_bit`); `Nearest` stays one
call. The alpha helpers run on `par` too. Still single-threaded:
`hdr::light_level` (a float sum kept in its original order).
