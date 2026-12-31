# Things worth knowing before editing (the numbered items)

Moved word for word out of CLAUDE.md on 2026-10-05 (the index is [CLAUDE.md](../../CLAUDE.md)). Item numbers ("item 33") refer to [pitfalls.md](pitfalls.md).

### Things worth knowing before editing

1. **Pipeline order is deliberate.** The graph's convert lowering fixes the
   order: source (ingest to linear PixlRGB, alpha split) → enhance → lens →
   retouch → colour policy's operator/look → grade → framing → resample in
   linear light → output sharpening → overlays → measure → sink, with one
   rounding at the sink ([graph.md](graph.md#the-convert-pipeline-nodespipeline-lowerconvertrs)).
   Channel count is the source's colour-channel count; depth applies at the sink.
2. **`uses_original_profile` is for lossless only.** Setting it because an ICC
   profile is present costs roughly 2× the file size on a lossy JXL frame.
3. **libjxl wants distance 0 *before* the lossless flag.** That ordering is why
   this crate wraps libjxl's C API directly instead of `jpegxl-rs` (which also
   cannot embed an ICC profile). The C API is declared by `src/jxl_sys.rs`,
   PIXL's own bindgen output (Pass 5, replacing the GPL-3.0 `jpegxl-sys`).
4. **libjxl box and JPEG buffers must not be grown while set.** The only correct
   sequence is release → resize → set again with the remaining tail. Doing it the
   obvious way is a use-after-free.
5. **16-bit samples are native-endian inside `Image`.** PNG is big-endian on
   disk, so the PNG paths swap; libjxl is told `Endianness::Native`.
6. **High-bit-depth HEIF samples are right-aligned** (0..4095 for 12-bit), spread
   across the full 16-bit range on the way in and narrowed back on the way out;
   both directions are exact.
7. **Alpha never enters the colour engine.** It carries no profile and must be
   premultiplied (not transformed) for resampling.
8. **JPEG APP segments are reordered on output** (JFIF, EXIF, XMP, ICC, IPTC,
   then the rest) — `img-parts` appends what it writes, which would otherwise
   leave EXIF behind the quantisation tables.
9. **A model never sees linear light as it stands, and the curve it reads
   through is stated.** Image models are trained on encoded pixels, so a
   model is shown sRGB `f32` (`ModelSpace::Srgb`) or the working space's
   linear samples through a curve the request states (`PixlRgb { encoding:
   Log { gain, peak } }`, Pass 137: odd, `−1..=1`, clamped at the peak and
   counted), and the answer is brought back the same way; the report's
   `model_space` says which. No curve is a default: a graph trained through
   one states it in its metadata (`pixl.model_space`), and a request that
   states another is refused by `model_space` when the graph loads. A
   learned demosaic states its own the same way
   (`DemosaicModel.encoding`, `pixl.mosaic_encoding`). An unbounded frame
   (a `RawMode::Scene` develop; a float file, from 0.21.0) is shown only
   through a `PixlRgb` curve: a step in an encoded space would clip it to
   `0..1`, so it is refused by its field (`enhance::unbounded_refused_by`).
10. **ONNX Runtime is loaded once per process.** `ort` binds to one library for
    the process's lifetime; a request naming a different `runtime_library` is
    refused by name rather than quietly served by the first.
11. **HEIF is written through libheif's C API.** `encode/heif_sys.rs` wraps the
    context, encoder, image, options and `nclx` profile. The output `nclx`
    (`Options::new`) decides the conversion matrix and the box, and
    `save_two_colr_boxes_when_ICC_and_nclx_available` keeps an ICC profile
    beside it. The `nclx` fields are set on the struct, not through libheif's
    setters (which refuse code points libheif does not know). Decoding stays on
    libheif-rs but for a subsampled picture's coded planes
    (`decode/heif_ycbcr.rs`, the C API: an output `nclx` libheif-rs cannot
    set); both crates link the one library, and `heif_init` is
    reference-counted.
12. **Every path rounds straight to the output depth.** Every graph edge
    carries linear PixlRGB `f32` (alpha in its own plane); the sink node
    (`EncodeFile` / `EncodeGainMapFile` / `EncodePlates`) moves through the
    stated signal and rounds **once** to the output depth. `TranscodeReport.loss`
    describes the byte-exact transcodes, which round nothing. A grade, a tone map or
    a linear resample is one rounding. **Into `Depth::F32` nothing rounds**
    (counted as zero): `dither::quantise` copies; `cms` takes `f32` as lcms2's
    float layout; alpha and depth go through `resize::convert_sample` (`v / max`
    in, `round(clamp(v, 0, 1) × max)` out); `Resample` works in `f32`; a sink
    without a float mode refuses it by `pixel.depth` (in `validate` when
    stated, at the sink when it is the source's own). The graph never resizes
    a rounded image: `Resample` runs on the linear `f32` image before the sink
    (`resize::resize_f32_with_alpha`).
13. **`Dither::None` is not a new path.** The float egress calls exactly the
    lcms2 transform it always did; only a requested dither takes the
    float-to-float route plus `dither::quantise`.
    `no_dither_rounds_exactly_as_the_colour_engine_does` guards the two.
14. **Assign builds its profile from the assigned space.** Any float work under
    `Assign` ingests and egresses through `to`, not the file's own claim — the
    assignment *is* the caller's statement of what the pixels are.
15. **Grade identities are bit-exact.** Every `Primary` step is skipped at its
    identity, and a whole op at its identity is skipped before it touches a
    sample: `Tone` at zero (`v + 0.0` would turn `−0.0` into `+0.0`),
    `WhiteBalance` at exactly 6504 K / tint 0, `Vibrance` 0, `HslBands` identity
    (no HSV round trip, no clamp), `Cdl` identity (skipping the ASC clamp), a
    `Lut` at amount 0, the `hue_vs_hue` (all `y` 0) and saturation curves (all
    `y` 1) dropped at plan time, an identity `Qualifier` keys and reports but
    writes nothing. A `master`/RGB `y = x` curve is *not* an identity (flat
    outside its points) and runs. The composites keep it: `w == 0` copies the
    input, `w == 1` keeps the layer's value, and between them `lerp_kept`
    returns the input wherever the result equals it.
    `every_identity_operation_leaves_every_sample_bit_identical` runs each op at
    identity alone, in a masked group and in a half-opacity masked layer over
    `−0.3, −0.0, 1e-8 … 4.0`, bits and clamps, at 1 and 7 threads.
16. **A mask is evaluated on the layer's input, not its output.** The single
    most consequential line in the masking code. A colour-keyed mask has to
    select what the caller saw when they made it.
17. **Polygon coordinates and feather radii are normalised**, so a look is
    resolution-independent and a preview and an export select the same region.
    Pixels would make the host responsible for a rescale it can get wrong.
18. **A masked group crops by its reach, and only exact sums make that sound.**
    It pads its support by `PlannedOp::reach`. A new spatial op must sum exactly
    (a fixed tap order, or fixed point) and state its reach, or report
    `usize::MAX` (as a denoiser does, because it *measures* what it is shown).
    Before Pass 9 the box mean's `f64` running sum could drift, so only
    pointwise groups cropped. The group's ops run one after another, so the
    pad is their reaches **added**; until Pass 129 it was the widest alone,
    and a second spatial op read the first one's values from the crop's edge
    (`a_masked_groups_crop_holds_its_operations_reaches_added`).
19. **A region is the full render, cut — for the operations that can promise
    it.** Masks are evaluated in frame coordinates over the region's window, the
    rasteriser is exact per pixel whatever the window or thread count, and the
    feather sums exactly, so the tests compare region renders byte for byte with
    the full render. Anything new that reads neighbours should either sum
    exactly or state its reach: in the graph, the plan walks rectangles
    backwards from the requested `roi` by each node's `Op::reach`
    ([graph.md](graph.md#planning-order-planrs)); there is no caller margin
    (`region.margin` is refused). A new spatial op adds its reach to its
    `Op::reach` (and the grade planner's `PlannedOp::reach` / `grade_reach`)
    or the region tests fail. **Dehaze and Denoise measure what they're
    shown** (the atmospheric light, the noise), so their reach is
    `Reach::Whole` (`exact: false`) unless a measurement is pinned. **A
    pinned value** (`RenderCache::pin`) stands for a node's output in every
    render: pinned measurements and a pinned `PlaneRefine` make a region of
    them the full render, cut, and change no sample. A new op that measures
    states `exact() = false` and `Reach::Whole` unless pinned.
20. **`threads` never changes a sample.** The rasteriser rebuilds, per run, the
    exact active-edge list the top-down sweep would hold; the feather's sums are
    exact; the rotation computes each pixel from its own taps; a vertical
    running sum is parallelised by columns, never by rows
    (`detail::box_columns`). A model step is bit-identical at any `threads`
    on one `ExecutionProvider` (CPU with `deterministic: true`); across
    providers it is not, because CoreML, CUDA and DirectML compute in their
    own order and precision, so every model report names the provider that
    ran, and a test or a cache key holds the provider fixed.
21. **The analytic colour path is lcms2, transcribed.** `cms.rs` reproduces
    lcms2 2.19's float pipeline for the built-in spaces — unroll (`v / 255` in
    `f32`), parametric curves via `EvalSegmentedFn` with its `(−1e22f, 1e22f]`
    domain, the joined matrix as a running `f64` sum, the reversed curve,
    `_cmsQuickSaturateWord` and `FROM_16_TO_8` — operation for operation. Any
    float on either side of an lcms2 transform takes that pipeline
    (`FloatXFORM`), which is why int↔float ingest and egress can be analytic
    too. Change a curve constant in `profile_for` and the analytic path follows;
    bump `lcms2-sys` and rerun `the_analytic_path_is_what_little_cms_computes`
    (every 8-bit triple and a dense float sample, bit for bit). Grey is
    transcribed too (`Stage::Grey`: curve → `GrayInputMatrix` (3×1, `InpAdj ×
    D50`) → `PickYMatrix` (1×3, `(0, OutpAdj, 0)`) → reversed curve, the
    matrices never joined, no 8-bit near-identity drop);
    `the_analytic_grey_path_is_what_little_cms_computes` holds every grey
    profile PIXL builds across intents, BPC, every 8- and 16-bit code and both
    egress depths — exact bits on x86-64.
22. **8-bit egress places samples among 255 step points** rather than evaluating
    the output curve (`cms::Steps`); exact because the packed code is monotone in
    the curve's input inside its domain.
    Into an embedded profile (Pass 124b, `cms::Coder`) the steps are per
    monotone piece, split at Little CMS's breakpoint (`R >= disc`): a
    reverse with s15.16-rounded parameters can step *down* there. A reverse
    Little CMS tabulated needs no monotonicity: its float evaluation reads
    the input through a 16-bit index, so 65 536 codes are exact.
23. **The coefficient callback runs inside libjpeg.** `enhance::jpeg::collect`
    is an `extern "C"` function libjpeg-turbo calls mid-transform: it must not
    panic out (its body is in `catch_unwind`), must skip the MCU dummy rows, and
    relies on the marker walk for tables — libjpeg latches a component's table at
    its first scan, and a progressive file may define tables between scans (the
    progressive-copy test holds this).
24. **The reconstruction's fidelity term skips DC on purpose.** Holding DC to its
    interval's centre keeps the staircase a banded gradient is made of; holding
    AC keeps the texture pure TV would flatten. Measured both ways (the numbers
    are on `JpegReconstruct`).
25. **ort 2.0.0-rc.13 cannot be asked twice after a failure.** Its
    `OnceLock::get_or_try_init` completes the `Once` even when the initialiser
    fails, so the next `get` reads an uninitialised value. Two such cells are on
    PIXL's path: the runtime library (`init_from`) and the DirectML API.
    `ai::runtime` opens and checks the library itself before ort sees it,
    remembers an ort load failure for the process, and asks for DirectML once
    (`DIRECTML`), answering every later request itself (a second failed
    registration used to SIGSEGV;
    `a_provider_the_device_lacks_is_reported_not_thrown` asks twice). Recheck
    both when bumping `ort`.
26. **On Windows the runtime's DLLs come from beside it.** A DLL's imports are
    not found beside the DLL, and the DirectML build of ONNX Runtime loads
    `DirectML.dll` by name only when the provider is first used — System32's
    older copy would win. `ai::runtime::open_runtime` loads a `DirectML.dll`
    beside the runtime first, by full path, then the runtime with
    `LOAD_WITH_ALTERED_SEARCH_PATH`, and keeps both open. Only the Windows CI
    job and the release load step run it.
27. **A model package's version is its content's.** Change a file or a `ref` in
    `roster.json` and bump that entry's `version`; `pack.mjs` fails a release
    that would publish other files under a version the registry has.
28. **A cancel check is never inside a codec, and never changes a sample.**
    `Cancel::check` is one relaxed load between steps; the sink is written after
    the last one, so a cancelled call leaves nothing behind. A new long loop
    should check between iterations (as `solve`, the tiler and the grade do); a
    closure handed to `par` cannot return an error — check around the `par`
    call, or stop the runs early and check right after it (as the measurement
    accumulator does).
29. **libheif 1.21's `heif_context_add_item` reports the wrong item ID** (1 for
    a third item); `heif_sys::Context::add_item` reads the new ID off the item
    list instead, and libheif hides every item it adds that way, which
    `finish_gain_map_file` undoes for the `tmap`. Recheck both when bumping
    libheif.
30. **`HDRGainMapHeadroom` is a ratio, not stops.** libultrahdr reads it as
    stops; the iPhone fixture's three headroom statements agree only as a ratio.
    The reader's unit test pins them to one another.
31. **A tone map's operator runs after the ingest, not in it.** The lens works
    on light, so `ingest_linear` stops at nits and `tone_map_tail` applies the
    operator (and an applied gain map's `hdr` limit) after the lens. Both are
    per sample; keep any new per-pixel-position work between the two.
32. **Lateral CA is in the source's primaries, never the working space's.**
    Anything that treats R, G and B as separate planes (CA, a per-plane DNG
    warp) must move into the source's linear primaries first
    (`cms::primaries_to_working`) — the working space's channels are mixtures of
    the picture's. A developed RAW also has its camera's planes (Pass 61): the
    develop sets `Meta::camera_planes` to the matrix it applied; DNG per-plane
    warps always use them, and lateral CA and an RGB flat-field do when `planes`
    says `Camera` (`lens::LensPlan::planes_to_working(primaries, camera)`). A
    new develop path must set it to the matrix it really applies, and a new
    per-plane stage must take a `ChannelPlanes` of its own (`Frame` the 0.16.0
    behaviour) and go through `planes_to_working`.
33. **Straighten runs through `warp::warp` now, byte for byte what it was.**
    Gate 2 moved `rotate_crop_f32` onto the general warp (colour and alpha in one
    pass, each channel divided by the alpha it gathered — the same arithmetic as
    premultiply → rotate → unpremultiply); eleven rotated renders hashed before
    and after were identical. Keep the unit-scale tap path (`AxisTaps` at `f ≤ 1
    + 1e-6` = `Taps::fill`) exactly as it is, and `FrameMap::scale_at` returning
    `(1, 1)` for a rotation.
34. **A heal's coarse levels stay inside the spot.** A coarse cell is solved for
    only when all four of its cells are; wider coarse domains diverged or
    crawled (a coarse level's Dirichlet zero sits half a coarse cell past its
    last cell). `heal::tests::every_shape_a_spot_can_take_converges` holds five
    shapes; rerun it after touching the transfers.
35. **A region with a retouch decodes more than its context.** The steps a
    region needs read their sources, which can lie anywhere: `needs` is the
    `Retouch` node's reach, the lens's `source_rect` grows it again in the
    graph plan, and the node cuts its output back to the asked rectangle. A new
    stage between the lens and the grade that reads far pixels must state that
    reach or the region tests fail.
36. **A fill's randomness is keyed, never sequenced.** Every draw is a hash of
    what it is for (seed, level, round, pixel, try), and the search's only order
    dependence is inside a fixed 64 px tile. A new random choice in `fill.rs`
    must be keyed the same way, or the fill depends on the thread count.
37. **An inpainter's mask polarity is always stated.** LaMa reads 1 as "fill";
    other exports read 0, or 255. `MaskTensor { hole, keep }` must differ, and
    `the_mask_polarity_is_the_one_the_request_states` sends both ways round.
38. **A fixed grid never enlarges a small crop.** `remove_crop` grows the crop to
    the grid's size in frame pixels when it can, so a small hole is shown to a
    512² model at its own scale (enlarging softened it visibly); a crop larger
    than the grid is unavoidably shrunk.
39. **A call holds at most one session guard at a time.** ort's `run` takes
    `&mut Session` and its outputs borrow it, so a `ModelSession` is a
    `Mutex<Session>` and `session::acquire` returns a `Held` that lives as long
    as the model is in use. Enhance steps drop their model before the next step,
    Remove steps run one after another, `run_ai` excludes both, and `segment` /
    the prompt calls copy every output out and drop the guard before the planes
    are made — so no call waits on itself and no two wait in a cycle. A
    same-thread second `acquire` is refused (`Model { stage: "session" }`)
    rather than deadlocking; keep any new model use inside that rule.
40. **The embedding's bytes are a format.** `PromptEmbedding::to_bytes` is
    documented in `src/ai/embedding.rs` and parsed back field by field
    (`tests/segment_prompt.rs` reads it as the doc states). Change the layout and
    bump `VERSION`; a reader refuses another version by name. The trailer is a
    SHA-256 of the body, so a damaged file is an `InvalidRequest` on `bytes`.
41. **A session's digest is guarded.** `ModelSession` hashes its model file
    lazily and keeps it (a client's has no file: its id and version stand); the file's length and mtime at load are compared first,
    and a file changed under a loaded session is refused (`hash-model`).
42. **libjxl's declarations are generated once and committed.**
    `src/jxl_sys.rs` is bindgen 0.73's output over libjxl 0.11.2's headers
    (`ci/jxl-bindgen.sh`, which checks the image's libjxl version first). Enums
    are newtypes over their integer, never Rust enums, so a status a later
    libjxl adds is a value, not UB; layout assertions for every struct compile
    on every target. libjxl 0.12's headers add only
    `JXL_ENC_FRAME_SETTING_OUTPUT_MODE` (40) and rename opaque structs
    (`gain_map.h` byte-identical), so these fit 0.12. Moving libjxl: rerun the
    script, `cargo fmt`, rerun the JXL scenarios and the repack/reconstruct
    pair. jpegxl-src's `build()` is a build-time tool (BSD-3-Clause by its
    manifest and LICENSE, though its `lib.rs` carries a GPL header); nothing of
    it is linked.
43. **Scene's demosaic is checked against rawler's to the photosite.** With
    rawler's two PPG slips put back into `demosaic::ppg`, `Scene` reproduces its
    pre-Pass-5 figure against `Develop` exactly (mean 218.0, p99 1985). rawler
    left the tree in Pass 6b, so the experiment now needs rawler 0.7.2 in a
    scratch crate; `tests/raw_sensors.rs` holds the phases and black level
    against a known scene, and `tests/dng.rs` the CFA's anchor against LibRaw.
44. **Markesteijn's tiles never read each other.** dcraw works in place, so its
    result depends on tile order. PIXL's tiles read the mosaic and the green
    bounds only, and each writes just its interior (one tile per pixel): that
    makes the output thread-independent. Inside a tile, steps 3b and 3c read
    values the same step writes, in raster order, as dcraw does: keep each
    tile's loops sequential.
45. **No C++ exception may reach Rust.** Every shim function is `noexcept` with a
    catch-all (LibRaw catches at its own entries; the shim is the backstop); the
    EXIF callback too. A new shim function follows the same shape and returns
    only fixed-width plain data, so `src/libraw_sys.rs`'s layout asserts hold on
    every target (regenerate with `ci/libraw-bindgen.sh`).
46. **`LIBRAW_NOTHREADS` stays undefined.** With it LibRaw keeps decoder state
    in function statics shared by every handle; without it the state is per
    object, which lets concurrent `convert`s decode at once (`tests/libraw.rs`
    holds four). A handle is opened per call and never shared (`Handle` is
    neither `Send` nor `Sync`). The one exception is `pixl_raw_cancel`
    (0.21.0, E6): it only raises two atomic flags, and `Handle::unpack`'s
    scoped watcher calls it on the handle while the calling thread unpacks.
47. **LibRaw's levels are final only after `unpack`.** It measures many cameras'
    black from masked photosites inside `unpack`, so `Sensor` is built after it;
    `probe` reads only what the container states, never levels. The black's
    pattern (`cblack[6..]`) and `xtrans`/`filters` are in visible-area
    coordinates: `Sensor` turns both into tiles anchored at the stored image's
    (0, 0) with a positive modulo.
48. **LibRaw reads no DNG outside the tests.** Its DNG reading (Pass 6a's
    stopgap) missed IFD0's colour tags, averaged BlackLevelDeltaH/V into one
    black and could not decode JPEG XL, deflate or lossy DNGs;
    `raw::sensor`'s DNG branch (`dng_matrices`) stays only for the
    reader-against-LibRaw test (`dng::read::tests`). CFAPattern holds TIFF/EP colour codes, which
    CFAPlaneColor maps to planes.
49. **A RAW's MakerNote stays with the RAW.** Its offsets point into the file it
    came from, and a Nikon's runs past a JPEG's 64 KB EXIF segment; the developed
    frame's EXIF leaves it out. The JPEG sink refuses an EXIF, XMP or IPTC block
    a segment cannot hold (`Metadata`, naming it) — img-parts would panic. A DNG
    carries it as DNGPrivateData with the original offset the shim records
    (`PixlRawExifEntry::offset`).
50. **A DNG's levels are the spec's, a camera format's LibRaw's.** The DNG scale
    is one gain, `1 / (WhiteLevel − the largest black)`, held in `Sensor` as a
    white per position of `black + range`; LibRaw's are per position and colour.
    The writer states the inverse (largest black + smallest range), so a
    camera's frame read back from its DNG develops as the camera file does
    wherever the range is one value (`a_rafs_dng_develops_as_the_raf_does`). A
    synthetic DNG must be made the spec's way (`tests/raw_sensors.rs`'s builder:
    `black + scene × (white − largest black)`).
51. **Value maps always run; the rest of OpcodeList1/2 runs on request;
    OpcodeList3 never does.** MapTable and MapPolynomial define a DNG's values,
    so they run under `OpcodeUse::Skip` too; the other mosaic opcodes run under
    `Apply` (Pass 60). The DNG writer reads with none of them and copies the
    lists, so nothing runs twice; keep that split when adding an opcode.
52. **A JPEG XL tile's bit depth is set after its buffer.**
    `JxlDecoderSetImageOutBitDepth` before `JxlDecoderSetImageOutBuffer` is a
    `JXL_DEC_ERROR`; without it a 12-bit tile reads 0–65535, not 0–4095.
53. **`par::map_ranges_min` spawns no empty runs.** It used to spawn the
    thread count's runs and leave the last ones empty (`count == 0`, starting
    at `units`; a caller slicing at it panicked at 28 threads, and
    `resize_f32` handed a zero-width band to fast-image-resize, failing by
    thread count). Runs are now cut to the coarsest `per` that covers the
    work, so every run holds work — a caller still sees `count == 0` only
    for empty (`units == 0`) work, in the single-run path.
54. **OriginalRawFileDigest is MD5 of the tag's data**, as the spec states and
    the DNG SDK computes; rawler hashes the uncompressed file and so rejects a
    spec-conforming digest. PIXL's test reads the fork itself.
55. **A band must run the whole frame's arithmetic.** PPG and the neighbour mean
    read a fixed reach, so a band read with that margin is exact. Markesteijn's
    tiles depend on where they start and on the frame's bottom rule, so X-Trans
    bands are its tile rows and `markesteijn_rows` runs the whole frame's tiles
    in frame coordinates. Anything new in `bands::run` that reads neighbours
    must state its reach in `Plan::margin` or reproduce the whole frame's
    placement; `a_frame_run_in_small_bands_is_the_frame_run_whole` is the check.
56. **The banded denoise holds a band until the next has read.** Each band reads
    its reach (`2 × (2^K − 1)` rows, 62 at five levels) beyond itself, which
    must still be the noisy input: `apply_rows` writes a band only after the
    following band has read its margin. Every band's σ is measured first over
    the whole frame's tiles, with the same reach of margin (Pass 94c); a band
    is a multiple of the 32-row tile, so its tiles are the whole frame's.
57. **The shim owns LibRaw's stream.** `PixlRaw::stream` is declared before
    `raw` so it outlives it; LibRaw deletes only a stream it opened itself and
    never touches ours in `recycle`. The count is reset before `unpack` and read
    after it, so only the decode is held to it.
58. **The fuzzers need LibRaw built by clang with their flags.** cargo-fuzz
    instruments only Rust; `CXX=clang++ CXXFLAGS="-fsanitize=address
    -fsanitize=fuzzer-no-link"` puts ASan and coverage into LibRaw and the shim
    (CMake reads both through the `cmake` crate). The fuzzers link pixl_libraw
    statically (`static-libraw`, which only `fuzz/Cargo.toml` turns on), and the
    static build's CMake compiler check archives instead of linking
    (`CMAKE_TRY_COMPILE_TARGET_TYPE`): the sanitizer runtime is rustc's.
59. **A model run is stopped only through `run_until_cancelled`.** It is the one
    place a token reaches inside a model: `segment`, the prompt calls,
    `benchmark` and (0.21.0, E6) every model of `convert` — the enhance
    chain's and `Resampler::Ai`'s tiles (`ImageModel`), the RAW denoiser and
    learned demosaic (`PlanesModel`), the inpainter — run through it. ONNX
    Runtime reads the terminate flag between graph
    nodes, so a provider that runs the graph as one node (CoreML) finishes it.
    The watcher is a scoped thread, unparked when the run returns. A stopped run
    leaves the session usable (the tests rerun it and get the same bytes). A new
    model call should run through it too. A session's *build* is another
    matter: ONNX Runtime takes no flag for `CreateSession`, so a load is
    checked only between its steps (`build_session`) and never abandoned on
    a thread (nothing of a call may outlive it).
60. **pixl_libraw is built one way, by `libraw-src/CMakeLists.txt`.** Cargo
    drives it (the `cmake` crate) and the same file ships as the rebuild recipe,
    so a user's rebuild is CI's build. It exports the shim's eleven `pixl_raw_*`
    functions and nothing else (hidden visibility, `PIXL_RAW_API`,
    `LIBRAW_NODLL`); macOS install name `@rpath/libpixl_libraw.dylib`.
    `libraw-src/build.rs` copies it into `target/[<triple>/]<profile>/` (tests
    and examples find it by rpath `$ORIGIN/..`, `cargo test`'s PATH on Windows);
    the Node `postbuild` copies it beside the `.node`
    (`scripts/copy-libraw.mjs`); release.yml stages it with
    `bundle-shared-libs.mjs --own-dir` (install name `@loader_path/…`, re-signed
    ad hoc). `scripts/rebuild-libraw.mjs` rebuilds it from the shipped archives
    and swaps it in; `__test__/raw.test.mjs` then develops a CR2 through it. A
    change to the shim's header: regenerate `src/libraw_sys.rs` and say so in
    `REBUILD.md`.
61. **A warp's sampler answers as if each pixel were alone.** `warp::warp` makes
    one sampler per run and asks for the run's pixels in raster order (a run can
    begin mid-row). `lens::Sampler` reuses green's boundary points only when one
    is the very point this pixel needs, else evaluates it — exact because `i +
    0.5 + 0.5` and `(i + 1) + 0.5 − 0.5` are both the integer `i + 1` in `f64`.
    Anything approximate (a coarse grid, an interpolated Jacobian) would change
    bytes: `the_sampler_is_positions_and_scale_at_bit_for_bit` is the check,
    item 33's hash comparison the proof.
62. **A grid's tiles each get an encoder of their own.** libheif 1.21's aom
    plug-in keeps a coded image's codec context until the encoder is released,
    so one encoder over every tile peaks above the single image. `encode::heif`
    builds a configured encoder per tile and drops it before the next; after the
    tiles, `set_primary` on the grid item. Tile (0, 0) gives the grid its colour
    properties, so every tile carries the ICC profile and `clli`. Alpha is
    refused on a grid, and a subsampled grid needs an even picture (MIAF).
    Recheck all of it when bumping libheif.
63. **libheif is read strictly.** Its default decode succeeds with a grid's
    undecodable tiles left green. `decode::heif::strict()` is the options every
    libheif decode in PIXL takes (`heif_ycbcr` sets `strict_decoding` itself); a
    new decode call must take it too. The usual cause is threads (a dav1d
    decoder per tile, a thread per core in each; no libheif 1.21 option lowers
    the peak of 2 692). The error names the grid and its tile count
    (`a_grid_of_many_tiles_is_read_whole_or_refused_never_wrong`).
64. **An AVIF's 1-thread file is not its 2-thread file.** From 2 up the bytes are
    identical; at 1 libheif leaves aom's row multithreading off. A test comparing
    AVIF bytes across thread counts must start at 2.
65. **libheif must be told the range before it decodes.** `heif_ycbcr` asks for
    the planes untouched by giving libheif an output `nclx` equal to the
    image's, full-range flag included (a wrong flag re-converts through RGB).
    The range is read as libheif reads it (item `colr`, a tile's, the SPS) and
    checked against the decoded `nclx` after (`Decode` if they differ). Recheck
    `coded_planes` when bumping libheif, and keep
    `the_arithmetic_is_libheifs_but_for_the_sampling` passing.
66. **libavif reads ISO 21496-1 with a denominator per value.** libavif 1.3.0
    takes flag 0x08 (one common denominator) for a reserved bit, so a
    common-denominator block makes the whole AVIF fail to open. PIXL wrote that
    form until Pass 73. `iso::serialize` writes the iPhone's form
    (`what_is_written_is_the_iphones_form`); the reader takes either.
67. **libheif writes the Exif item's offset itself.**
    `heif_context_add_exif_metadata` finds the TIFF header and writes the 4-byte
    offset, so the AVIF sink hands it the bare TIFF block. JXL's form (a zero
    offset first, `metadata::offset_block_from_tiff`) is for the JXL `Exif` box
    only: handed to libheif it put four zero bytes in front of the TIFF data.
    `the_metadata_items_hold_the_source_blocks_verbatim` reads the item from the
    file's boxes.
68. **A camera profile is baked one way.** `profile::bake` (`AB · CC · CM`, the
    calibration's sum in its own order) builds each XYZ → camera matrix in the
    DNG reader and for a `CameraColour::Stated` profile, and stated calibrations
    are sorted as the reader sorts them (temperature, then light code). That
    makes `probe`'s profile stated back the file's develop to the bit. A new
    reader builds through `bake` too. A DNG whose CFAPlaneColor is out of order
    has its parts relabelled and baked again.
69. **A colour-matrix profile white-balances in the camera's own space.** The
    colour-matrix path is `XYZ = CM⁻¹ · diag(CM · W) · diag(1/n) · raw`
    (`colorfit::harness::color_matrix_path`): von Kries in the sensor's space
    (Bradford's only for a sensor whose space is Bradford's cone space). The
    forward-matrix path adapts by Bradford in XYZ. Per-channel sensor gains
    cancel exactly, which is why LibRaw's Adobe matrix can be measured against
    rawtoaces-data's relative sensitivities. A fitter must fit for the path the
    profile will take.
70. **The sweep's lists are the database.** `REFUSED`, `WITH_THE_THIRD` and
    `BEHIND_UNDER_LED_B5` (in `colorfit::database`; `tests/colour_accuracy.rs`
    holds them to the sweep) are which bodies the database holds, and on what
    terms. A change to the fitter, the lights or the bar can move a body across
    them: then a maintainer decides; the lists are not simply updated, and a change
    that moves them is a new database version (item 75). The fitter's colour
    matrix is derived from its forward matrix; fitting a CM alone would break
    their agreement at the light's white.
71. **The master's limits move only what they hold down.** A negative working
    channel is a colour outside the primaries, not an error: `master::hold`
    writes a pixel only when the limit or the path to white changes it and keeps
    a negative channel the path leaves alone; the output maps the rest (zeroing
    negatives moved dark reds by 300 16-bit codes). Below white no display tone
    map runs at all: a per-channel clip at white in the working space is not the
    SDR space's clip, and only the latter keeps an unedited photograph the plain
    conversion. Since Pass 78 `hold` states colours in the output's primaries
    and holds them from PixlRGB; the rule is the same.
72. **A field that changes the frame before the seam joins the cache's record.**
    A render from a master cache starts at `MasterCacheSource` and skips
    everything before the seam (the decode, a gain map, orientation, the enhance
    chain, the lens). A field that changes the frame there must get a digest in
    `master_cache::settings`, and a refusal in `validate_master_cache` if it
    runs only after; otherwise a cache made without it renders as if it were
    set. Changing *what* runs there needs nothing (the engine version rebuilds
    the cache). `tests/master_cache.rs` holds every source kind to the
    original's bytes.
73. **libheif stays open once PIXL has used it.** libheif loads its plugins when
    its `heif_init` count leaves 0 and unloads them at 0, and each load takes
    glibc's static TLS again (in the Fedora image the 15th AVIF export in a row
    could not load libgomp). `heif_sys::keep_open` makes one unmatched
    `heif_init`, under a lock, before anything else touches libheif:
    `Library::new` and every `LibHeif::new()` site call it (libheif-rs ignores
    `heif_init`'s error, so the decode sites map `keep_open`'s). A new libheif
    entry calls it first too. `tests/heif_open.rs` is the case, in a binary of
    its own. Library state, like ONNX Runtime's, nothing the caller made.
74. **An opcode list is planned whole before it runs.** `opcode::plan` decides
    every opcode of both lists before List1 touches a sample, so a refusal never
    leaves a half-corrected frame. Under `Skip` nothing but the value maps runs
    and nothing normalises the frame, so `Skip` is the pre-Pass-60 reader byte
    for byte: keep it so (a new opcode runs only under `Apply`). Each opcode
    writes from its own value or (bad pixels) values read before it, in whole
    rows (`the_thread_count_changes_no_sample`). A new opcode that reads
    neighbours collects its writes first, as `bad_constant` does.
75. **A camera database version is frozen, and names match exactly.** A host
    stating `Pixl { version: 1 }` must get the same colour from every engine
    that holds v1: `every_version_is_the_file_it_was` pins each file's SHA-256,
    and CI's lint job writes the newest again from the pinned data and fails on
    a byte. Anything that would change what `colorfit database` writes moves
    `colorfit::database::VERSION` on, and the new file goes beside the old in
    `database::VERSIONS`; an old file is never edited. Names match as stated,
    trailing NULs and spaces trimmed and nothing else: another body's colour is
    worse than a refusal. A LibRaw name must be one LibRaw gives
    (`every_libraw_name_is_one_libraw_gives`; recheck when bumping LibRaw), and
    a DNG name is listed only from a real file.
76. **Rec.2020 is a signal's primaries; PixlRGB is the working space's.**
    Anything defined on a Rec.2100 signal's channels (PQ and HLG, BT.2390 and
    BT.2446, the HLG OOTF, `ToneMap`'s operators, ICtCp, MaxCLL) takes the
    working values into Rec.2020 first (`pixlrgb::to_rec2020`) and back after; a
    step that forgets it runs on PixlRGB's channels and nothing fails — the
    numbers are only wrong. A new grade step in the master is guarded for free
    when it is a stage (the lowering puts a `MasterGuard` after each stage and
    layer composite); one that writes the working picture outside a stage must
    add its own.
77. **A learned demosaic sees its own pattern from every window's origin.**
    demosaicnet's convolutions learned one phase (Bayer `G R / B G`, its
    X-Trans cell): `demosaic_model::Learned` pads the top and left so the
    padded frame starts on it (`alignment`), extends every edge by mirroring
    onto the nearest photosite of the same phase (`mirrored`; plain mirroring
    breaks X-Trans), and refuses a tiling whose windows start off the period
    (`raw.demosaic.tiling`: 2 for Bayer, 6 for X-Trans, so 95c's `Fixed` 512
    with overlap 32 is Bayer's only). A wrong phase still runs and still
    looks like a picture; only colour and fine detail are wrong. Under
    `MosaicEncoding::Demosaicnet` (a `Curve` has no `k`: each sample goes
    through the stated log curve, clamped at its peak) the model
    reads the white-balanced mosaic ÷ `k = min(4, max(1, the area's largest
    sample after the band steps))`, through the sRGB curve, and its answer
    is multiplied back: `k` is one figure for the whole area, found before
    any band runs, so a band or a thread count never changes it (a per-band
    `k` would seam). Past the cap the samples above 4 are clamped and their
    neighbours are the classic demosaic's. Its cost is measured (Kodak
    CPSNR 42.08 at `k` 1, 42.00 at 2.2, 41.76 at 4): moving the cap moves
    that, and needs a measurement. Bands of its answer are the whole run's, bit
    for bit, because each is a part of the whole frame's tile grid and each
    band's mosaic rows come from the band steps with a partial `keep`
    (item 55) (`bands_are_the_whole_run_bit_for_bit`,
    `bands_are_the_whole_run_under_the_opposed_inpaint`); a band cut any
    other way is not. **The engine's pattern is the one every graph is
    fed**: PIXL's own students are trained on another phase (RGGB; dcraw's
    X-Trans tile from the crop's corner), and it is the trainer's exporter
    that moves the tensor inside the graph so the trained pattern starts the
    net (`pixltrain.export.EngineDemosaic`: one column for Bayer, two rows
    and columns for X-Trans; the engine and the exporter hold the same pattern vectors). A graph exported without that
    move runs, and is wrong the way a wrong phase is. **A noise map** (Pass
    138, `DemosaicModel.noise`) is each photosite's own value (reach 0), made
    from the rows a band asks for, from what the model reads *after* the
    white balance with the noise stated *before* it (`g · √(k · x / g + σ²)`
    times the curve's slope: without the multiplier red and blue are told
    too little); `MosaicNoise::Measured` (or `MeasuredFloor`) is read once over the whole area's
    scaled mosaic before any band runs, like `k`, so a region or a band
    never changes it (`bands_are_the_whole_run_with_a_noise_map`,
    `a_measured_noise_is_the_whole_frames_whatever_is_rendered`).
78. **A part plane's left is the subject's or the image's, and the model's
    card rarely says which.** Measure it against a set whose convention is
    verified from its own truth, and state it beside the plane, as item 37
    states polarity. BiSeNet's `l_*` and Face Mesh's `LEFT_*` are the
    subject's left (the image's right). Against LaPa, whose "left" is the
    image's, BiSeNet's sided classes scored about 0 (Pass 95e). `faces`'s
    `left_*` outlines say so on the field, and `tests/faces.rs` checks it on
    upright faces. A wrong side still runs and still looks like a mask;
    only the side is wrong.
79. **An embedded profile must describe the pixels' colour model, and two
    paths never ask Little CMS.** An RGB file can carry a grey profile
    (COCO's `000000098287.jpg`, Nikon's "NikonGrayG1.8"), a grey one an RGB
    profile. Little CMS refuses the transform, unnamed (`ObjectCreationError`),
    but `Preserve`'s copy path builds none and would write the lie, and a node
    that passes a description without a transform would label its pixels with
    it. So the check is made right after the decode, on every node or call that
    honours the profile (`cms::check_embedded`), by the call's field: `color`
    (`Assign` is the override and skips it), `encode` on the repacks,
    `source`, `overlays[i].source.*`, and `inputs` on a caller's image. A new
    call that reads a source's own description calls it before its plan; a new
    path that carries a profile without a transform is the one to watch
    (`tests/profile_mismatch.rs`).
80. **A caller's file is written through `atomic_write`, never `fs::write`.**
    Playroom puts engine hosts to sleep by killing them (Pass 114); a kill
    mid-`fs::write` leaves a truncated file over the old one. Every path the
    engine writes for a caller goes through `atomic_write::write_atomic` (a
    flushed temp beside the target, renamed over it), which also keeps what
    `fs::write` did with links, permissions and read-only files. A new sink,
    sidecar or cache file written to a caller's path calls it too
    (`tests/atomic_write.rs`). Test code and developer tools may write
    directly.
81. **A smoothed op's field has no gain at a pixel with a negative input
    channel.** `smoothing::field` splits the op's change into a gain `2^ℓ`
    and a remainder `Δc = out − in·2^ℓ`; the remainder carries `in_k / Y_in`,
    bounded by `1/w_k` only while no channel is negative. With mixed signs
    `Y_in` cancels to 0 or below and the field becomes 16 stops and 1e4,
    which the filter spreads into blobs (Pass 126, a photo of a tree). So
    where the input has a channel below 0, `apply` takes ℓ = 0 and
    `transfer` measures both lumas as `Σ w·|v|` (`Site`), and the Decision
    copy (`smooth_chroma`) uses the same luma rule as `field` and
    `transfer`; everywhere else is the old arithmetic, bit for bit
    (`a_pixel_with_no_negative_input_keeps_its_field`). A new smoothed op, or
    a new way of splitting the change, keeps that gate. Likewise an op that
    reads HSV decides on the in-gamut copy (`grade_run::in_gamut`) and
    passes the part below 0 through, never clamps the sample: a clamp
    is a per-pixel step the smoothing cannot represent, and it removes
    colour Full HDR's gamut step should see. Since Pass 126b that is every
    HSV round trip (Vibrance, HslBands, Primary's hue shift, the Curves hue
    curves; a rotation adds the part back unrotated, `rotate_in_gamut`), and
    Primary's gamma is the identity below 0. **Deliberate, not to be
    "fixed":** Qualifier's key (`key_weight`) and Defringe read HSV of the
    *signed* sample. Nothing is floored there, and an out-of-gamut colour
    reading `s > 1` is "more saturated than any in-gamut colour", which is
    honest for a selection.
    **And near zero (E63, 0.21.0):** the same gate takes a pixel whose
    output has a channel below 0, whose `Y_in` or `Y_out` lies below
    2^−12, or whose luma moved more than `NEAR_STOPS` (4) stops — `ℓ = 0`,
    the whole change as remainder, at `Site::Apply` and `Site::Transfer`
    (not `Site::Kept`, Dehaze, whose `ℓ` is never filtered). And the
    filtered `ℓ'` is held in the range of `ℓ` over the filter's footprint
    (`Hold`, the cells `±(2 r_s + 1)` about the pixel's, inside `reach`).
    Without both, an additive op that sends a dark pixel to 0 (Tone's
    Shadows/Blacks, a negative lift) gives `ℓ ≈ −17` beside `−1`, and the
    guided filter's fit, not a convex mean, extrapolates large positive
    gains onto the pixels around it: white patches. A new filtered plane of
    the field takes the same hold; the hold reads the field before the
    filter overwrites it.
82. **Reaches add along the run; a mask beside its ops takes the wider.**
    An op reads the previous op's output, so two spatial ops in a stage, two
    stages or two layers need their reaches summed; a layer's (or group's)
    mask reads the same input as its ops, so the wider of the two counts. A
    masked group's crop and `GradeReach` both follow this (Pass 129). A
    measured op (`usize::MAX` in `reach`) has a finite `window` too, which
    `Reach::pixels` counts while `Reach::measured` names it.
83. **Metal compiles WGSL with fast math; an error-free transform needs the
    opaque word.** wgpu-hal (30) builds Metal libraries with
    `MTLCompileOptions::new()`, setting only `preserveInvariance`, so Apple's
    default fast math is on, and the compiler may reassociate. Knuth's
    `two_sum` error `(a − (s − bb)) + (b − bb)` can then become `a + b − s`,
    exactly 0. The master's guard in double-single (Pass 116d) lost its low
    words that way: the Mac decided ~116 hard cases apart, worse than plain
    f32, while the same code in Rust f32 decided none apart
    (`gpu::tests::the_shaders_decision_in_f32_decides_the_hard_cases_as_the_guard`).
    In `src/gpu/guard.wgsl`, **every intermediate of an error-free sum goes
    through `opaque()`** (XOR with a buffer word that is 0, which the compiler
    can't see), so no two can cancel algebraically. Any new double-single or
    compensated code goes through it too, and gets a Rust f32 emulation test
    beside it. **So does a sum that picks between candidates** (PPG's
    gradients, `raw_ppg.wgsl`): fused or reordered, a near tie falls the other
    way than on the CPU. Also send differences of close constants (a short edge's
    direction) precomputed in f64, never subtracted in the shader. **The
    other kernels** (ingest, the space moves, Primary, Tone, HslBands, the
    check, alpha) rely on no exact float ordering: they are straight f32
    transcriptions held to the CPU by the parity bar (116c's Mac runs:
    8-bit ≤ 1, F32 ≤ 4e-5), and the check reads exponent bits, which fast
    math can't fold.
