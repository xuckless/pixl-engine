# RAW to pixels, the camera's colour and the camera database

Moved word for word out of CLAUDE.md on 2026-10-05 (the index is [CLAUDE.md](../../CLAUDE.md)). Item numbers ("item 33") refer to [pitfalls.md](pitfalls.md).

## RAW to pixels

A sensor mosaic is not an image, so turning one into pixels is always explicit:
`request.raw` is required whenever a RAW source targets anything but DNG, and
forbidden otherwise.

**Two decoders.** A DNG (a TIFF structure whose IFD0 states a DNGVersion) is
read by PIXL's own DNG reader ([DNG](dng.md#dng-srcdng)); every other RAW by
**LibRaw 0.22.2**, built from its unmodified source
(`libraw-src/LibRaw`, the release `ci/libraw.json` pins) with PIXL's C++ shim
(`libraw-src/shim/pixl_libraw.{h,cpp}`, MIT, declared by `src/libraw_sys.rs`,
wrapped by `src/raw/libraw.rs`) into one static archive compiled into the library, taken under CDDL-1.0 (item 60). The reader states the
levels, layout, matrix, white balance, orientation and EXIF; **everything after
the decode is PIXL's**, on the caller's threads, from one view of the frame,
`raw::sensor::Sensor` (samples — 16-bit, or a float DNG's `f32` — the CFA
anchored at the stored image's (0, 0), black per position and sample with a
DNG's row and column deltas, white, active area and default crop, matrices,
as-shot neutral). 

**In bands** (`src/raw/bands.rs`, item 55). Develop and Scene never
hold a second full frame: `bands::run` takes the area in bands of rows, each
read with the rows its rebuild reaches (PPG 8, neighbour mean 4,
`InpaintOpposed` 2 more), scaled, balanced and stepped on the mosaic, rebuilt,
finished per pixel and written straight to its upright place
(`bands::Oriented`), so `orient` copies nothing. Bit for bit the whole-frame
develop (`a_frame_run_in_small_bands_is_the_frame_run_whole`). X-Trans bands
are Markesteijn's tile rows (`demosaic::markesteijn_rows`); the opposed
inpaint's chroma is summed first over the whole frame in 64-row blocks; Scene's
`denoise` runs after, on the upright frame, in bands of ~4 MP (at least four
times its reach) with the reach's rows either side (`denoise::apply_rows`,
item 56), every band's σ measured first over the whole frame's tiles. Peak memory above the start (`tests/raw_memory.rs`, held under **2 GB
at 100 MP**, on 8 threads, the 16-bit file the test writes included): CR3 17 MP
Scene 442 MB; ARW 60 MP 1143 MB; GFX100S RAF 102 MP 1872 MB in 4.3 s (opposed +
denoise 1859 MB, Develop 1828 MB). The frame alone is
1221 MB of `f32` at 102 MP.

**Side by side** (2027-01-02). One thread takes a band through every step by
itself and the threads take the bands from a queue: nothing is joined between
the steps, and a band's samples stay in one core's caches. A band holds
786,432 photosites, as 64 to 128 rows (128 up to 6144 wide, 67 at 11648): a
24 MP frame then has more bands than a machine has cores, and PPG's 10 rows of
context either side stay under a quarter of the work again. At most 8
bands are in flight (`BANDS_AT_ONCE`), each with its own mosaic and camera RGB
and finished 32 rows at a time, so the peak does not grow with the threads past
that. Where there are fewer bands than threads, a band has its share of them. X-Trans's bands are whole rows of
Markesteijn's 512-row tiles and run one at a time on every thread, as do the
passes of the learned demosaic and the pool export, which need the rows in
order (`bands::run_in_order`). Each band writes its own part of the upright
frame, turned or not, a row locked only while it is copied into
(`bands::Placing`). The samples and counts are the same at any thread count
and band height. LibRaw's mosaic is also copied out of the decoder, and a DNG's
LinearizationTable applied, on the caller's threads.

The defect repair covers a band's margin rows too, wherever their
neighbours are held, and counts only the band's own (2026-12-22; before, a
defect within the rebuild's reach of a band's edge was repaired in one band
and not in the next). The passes that read the whole area before the bands
(the opposed chroma, Diffused's field, on the CPU and the GPU) read the
repaired mosaic too. A scene develop is decided whole before a photosite is
read (`raw_scene::decide`), once for the CPU and the GPU
([graph.md](graph.md), "RAW").

The CPU's mosaic loops walk rows by the filter's phase (2027-01-02), and the
samples are the same to the bit (each held to its plain form by a test): the
repair lists same-colour offsets once per phase of the tile, stops a photosite
at the first neighbour within the deviation and keeps only the replacements
(no copy of the mosaic); scaling, white balance and the opposed inpaint read
levels, gains and colours from rows laid out beside the mosaic; PPG works out
every column of a row's interior and selects by phase.

**Half size** (`RawResolution`, on Develop and Scene, no default): `Full`, or
`Cell` — one pixel per cell of the filter array, each colour the mean of its
photosites, no demosaic. The cell is the smallest square dividing the tile in
which every cell holds every colour equally often (`bands::cell_grid`): 2 × 2
for Bayer and four-colour tiles, 3 × 3 for X-Trans; 2 × 2 from the corner for a
frame with none. The frame is the cells wholly inside the area (and default
crop); the report reads e.g. `"cell means 2 × 2, Bayer RGGB"`. Develop with
`demosaic: false` is refused by `raw.resolution`. Exactly the cell means on
every Bayer phase and X-Trans shift (`tests/raw_sensors.rs`); on the CR2 channel
means within 0.1% of the full develop (`tests/raw_scene.rs`). CLI `--raw-half`.

**Binned** (`RawResolution::Binned { factor }`; a thumbnail,
filmstrip and high-MP proxy option): one pixel per `factor × factor` block of photosites,
each colour the mean of its photosites in the block: `Cell`'s means over a
block of whole cells on the cell's grid (`CellGrid::blocks`), after the same
highlight step on the mosaic and after Scene's mosaic denoiser, which a block
averages as a cell does. `factor` is a multiple of the cell's side and
`1..=64`, refused otherwise by `raw.resolution.factor` (the bounds before a
byte is read, the cell multiple once the sensor's cell is known). At the
cell's side it is `Cell`: the same grid, bytes and line. Otherwise the line
reads e.g. `"block means 4 × 4 (2 × 2 cells of 2 × 2), Bayer RGGB"`. Exactly
the block means on every Bayer phase and four X-Trans shifts, at any thread
count (`tests/raw_sensors.rs`). It pays where a cell is still bigger than the
proxy: 61 and 102 MP bodies at factor 4 (2388, 2904 px), and thumbnails at
factor 8 on any body; a 24 MP 2560 px proxy is `Cell` then a resize. B0's
timings are recorded; B1
(`tests/denoise_export.rs`, 94c's bar on a binned preview) is ignored, run
run alone. **A binned frame's noise isn't
the export's** (B1: chroma 19–22% apart on a 24 MP CR2, the a7R IV's luma 25%,
against 94c's 15%), so noise reduction and sharpening are judged on a Cell or
Full proxy (HR-0.19-1). A frame that keeps no whole cell or block is
refused (`raw.resolution`).

- **`RawMode::Develop`** (`src/raw/develop.rs`): a clamped, display-ready
  16-bit render in six toggles, `Scene`'s machinery in `Develop`'s terms (maths
  on the module): scaling (off: `v/65535`); white balance on the mosaic,
  smallest multiplier 1; the demosaic (PPG for Bayer, Markesteijn for X-Trans,
  `demosaic::bilinear` — each photosite's own value, other colours the 3 × 3
  neighbour mean — for any other tile, CYGM/RGBE included; off, the mosaic as
  grey); the crop; calibrate (camera → linear sRGB through the camera's colour,
  `colour`, at the as-shot white —
  [The camera's colour](#the-cameras-colour-srcrawprofilers) — a balanced (1,
  1, 1) standing for a missing neutral; a four-colour sensor's 4 × 3 through its
  pseudo-inverse; then Develop's highlight knee, below); the sRGB curve.
  **`white_balance` and `calibrate` are independent.** Without calibrate the
  frame is camera RGB, no colour space: any policy but `Assign` is refused by
  `raw.calibrate`; calibrate with demosaic off on a CFA, and a camera with no
  matrix, are refused by `raw.calibrate`; a four-colour sensor without calibrate
  is refused (its fourth channel is not alpha). A monochrome sensor gives one
  grey channel; a linear frame skips the demosaic. **Develop = Scene → sRGB to a
  code** where nothing clips (CR2: mean |Δ| 0.0013, max 1 of 65535).
- **Develop's highlight knee** (`develop::highlight`).
  Negatives go to 0. A pixel whose largest channel `m` is at or below
  `DEVELOP_KNEE_START` (0.8) is untouched, bit for bit. Above it:
  `shoulder(x) = S + (1 − S)(1 − e^{−(x − S)/(1 − S)})`,
  `d = 1 − e^{−((m − S)/τ)²}` and `out_c = (1 − d)·shoulder(v_c) + d·shoulder(m)`.
  - The shoulder's scale is `(DEVELOP_KNEE_END − START)/2` = 0.2 = `1 − S`
    (END 1.2: there the max has used 87% of its room), so value and slope
    are continuous at `S`.
  - τ is `DEVELOP_KNEE_WHITE`, 1.8 (picked 2026-10-07): the
    slowest τ measured and the only one at which the red sofa's crop has
    no speckle (0.021%; 0.20% at 1.28, 1.0% at 0.8, where the whitening's
    steep gain turns noise into steps).
  - Every output is non-decreasing in every input channel and never above
    1. Code 65535 is reached only for `m` ≳ 2.83, in the max channel.
  - A hard switch at `max = 1` (`(v/max + ‖v‖/√3)/2` above it) jumped up to 0.25 linear,
    so noise flipped neighbours across it (the red sofa's speckle: 6.4% of the sofa crop's pixels had a 3 × 3
    neighbourhood straddling it; 3.10% of it speckled by
    `tests/develop_knee.rs`'s measure, 0.021% with the knee) and bright
    saturated colours clamped flat (25.38% of the crop at code 65535,
    1.54% with the knee).
  - **What it costs, stated plainly: bright orange and skin highlights
    drift toward yellow.** Each channel past 0.8 is shouldered on its
    own, so a channel near the max is pulled toward it. OKLab hue, out
    against in: skin `(1, .78, .62)` +10.7° at `m` 1.0 and +29° at 1.5;
    orange (HSV 30°) +19° at 1.5; yellow (60°) within 2°. This was chosen (2026-10-07) over:
    - the ratio form, the max's shoulder on the pixel's chromaticity,
      which keeps hue within 5° but kept the sensor's false colour where
      green clipped (the sofa's cream pillow went pink: chroma 0.031
      against 0.007) and could lower one channel as another rose (by up
      to 0.25 at τ 1.8);
    - that ratio form after `Scene`'s Blend (the rebuild-first form,
      white pillow, same dip).
    **`RawMode::Scene` into F32 keeps the hues** for any host that needs
    them.
  - **Why 0.8, and what it costs:** no C1 map of `[0, ∞)` into `[0, 1]` can
    leave 1.0 untouched. Develop, a clamped display render, gives up
    exactness for unclipped highlights between 0.8 and 1 so that it has no
    hard switch. `RawMode::Scene` into F32 keeps every highlight as it is
    (the host rule for a RAW master).
  - `CameraPlanes::clipped_pixels` counts the pixels the knee changed,
    every `m > 0.8`.
  - Tests: the unit tests in `develop.rs` (K1 untouched below 0.8; K2
    continuous; K3 monotone along 97 rays, to 4 f32 ulp; K4 below 1; the
    cross-channel drop held at 0); `tests/develop_knee.rs`, by hand on a private CR2 (ignored; K5 speckle ≤ 0.05% of the sofa crop, K6 1 thread =
    7, K7 reported).
- **`RawMode::EmbeddedPreview`**: the largest preview LibRaw lists that PIXL
  decodes (a JPEG through turbojpeg, or an 8-bit bitmap; 16-bit PPM, layered or
  Rollei bitmaps, Foveon's and JPEG XL previews are skipped), turned upright by
  its own directory's orientation when that is not 1, else the frame's.
  `sRGB`, the frame's EXIF without Orientation. A DNG's is the largest
  NewSubfileType-1 image PIXL's reader decodes (baseline or lossy JPEG, JPEG XL,
  8-bit RGB or grey), described by its PreviewColorSpace (sRGB, Adobe RGB, grey
  gamma 2.2; ProPhoto skipped) and turned by IFD0's Orientation. No decodable
  preview is `Unsupported "raw embedded preview"`.
  **Reduced:** `ConvertRequest::decode_reduce` (`Half`,
  `Quarter`, `Eighth`) decodes a camera format's JPEG preview through
  libjpeg-turbo's scaled IDCT, `ceil(w / d) × ceil(h / d)` before it is
  turned; the same bytes at any `threads`. The preview chosen is the same one
  (the order does not change); a bitmap preview, a lossless JPEG preview and
  a DNG's preview (PIXL's tile reader has no reduced decode) are refused by
  `decode_reduce`, never passed over for another. `limits` hold the reduced
  frame. `tests/preview_probe.rs`.
- **`RawMode::Scene { white_balance, highlights, crop, denoise, resolution,
  colour, dng_opcodes }`** is PIXL's own develop (`src/raw_scene.rs`), for
  editing into headroom, in this order:
  - **scaling** (`raw_scene::scale`): `(v − black) / (white − black)` per
    photosite position and sample, in `f32`, nothing clipped. Levels from
    LibRaw after `unpack` (item 47): black = `black + cblack[COLOR] + cblack[6 +
    (r % cblack[4])·cblack[5] + c % cblack[5]]`, made one tile anchored at the
    stored image's (0, 0); white = the camera's own per-colour statement where
    it gives one below the file's maximum (LibRaw's `linear_max`), else
    `maximum`. A DNG's levels are the spec's (chapter 5, item 50). Over the
    demosaic's area only: the active area (`DngCrop::ActiveArea`/`Best`) or the
    whole stored image (`None`).
  - **white balance on the mosaic**: per-CFA-colour multipliers normalised to a
    minimum of 1, so `1.0` is the weakest channel's clip. `AsShot` is
    `1/cam_mul` (a DNG's AsShotNeutral); `Stated { temperature_kelvin, tint }`
    is the camera's response to `white_xyz(T, tint)` through the matrix at `T`.
  - **the highlight step** (`Highlights`, no default): `Clip` clamps at 1.0 on
    the mosaic and after the demosaic; `Unclipped` leaves values alone; `Blend`
    is dcraw's `blend_highlights` after the demosaic; `InpaintOpposed` is
    darktable's on the mosaic (clip at 0.987, a reference from the other two
    colours' 3×3 means, each colour's chrominance summed in `f64` near clip, in
    fixed 64-row blocks); `Diffused` (lightcraft study #5
    reimplemented) rebuilds a clipped channel from the colour around it,
    carried from any distance.
    - **Diffused's first pass** runs over the whole area before the bands,
      with no demosaic (item 55: its reach is the area; the step it feeds is
      pointwise, so a band reads no margin for it). It cuts the white-balanced
      mosaic into 6 × 6 photosite blocks on the frame's cell grid (whole cells
      on Bayer and X-Trans; never the region's). Per block and colour: the
      clip weight, the mean of `smoothstep(0.90, 0.987, v)` on the sensor's
      values, and a chromaticity from the photosites' weighted means, trusted
      by `1 − max` of the weights. A pyramid of trust-weighted 2 × 2 means
      fills it coarse to fine; each block sums in `f64` alone, so threads
      change nothing.
    - **Per pixel,** after the demosaic where `Blend` runs, with the clip
      weights and the colour sampled bilinearly at the pixel's centre (so
      no pixel's own noise switches it): the sum estimated from the less
      clipped channels, bounded below by the clipped ones, and each channel
      moved toward that colour by its weight. Continuous, monotone in every
      channel, never lowers one, and exactly `Unclipped` where no block
      nearby comes within 0.90 of clip. Why the weights are spatial: a
      per-pixel threshold must rise as steeply as the hidden signal (a slope
      near 15 on the red sofa), which turns noise into speckle.
  - **the demosaic** (`src/demosaic/`): Lin's PPG for Bayer in any phase
    (written from his description; item 43), Markesteijn's one-pass for X-Trans
    (written from dcraw 9.28's `xtrans_interpolate`: float, unclamped, tiles
    that never read each other — item 44 — all four directions' green blocks
    filled). Any other RGB layout is `Unsupported "raw scene develop"`. Rows or
    512 px tiles on the request's threads, bit-identical at any count.
    - **`SceneDemosaic::Ahd`** (`src/demosaic/ahd.rs`): AHD
      (Hirakawa & Parks 2005) for a Bayer sensor in any phase, ported from
      LightCraft's `ahd.rs` at 5cee0c0 (MIT, of its MIT OR Apache-2.0; the
      notice ships as `licences/craft-NOTICE.txt`), with the paper's
      artifact reduction written from the paper (3 passes of a 3 × 3 median
      on R − G and B − G, each photosite keeping its sample). Its homogeneity
      reads the camera's own CIELAB (`camera → XYZ` ÷ D65's XYZ).
    - **Reach 8** (5 for the interpolation in 128 px tiles with a 6 px
      margin, 1 per median pass), reflected at the frame's edges, so a band
      reads 8 rows beyond its own and any tiling or thread count gives the
      same bytes.
    - **Refused by `raw.demosaic`:** an X-Trans sensor (Classic gives it
      Markesteijn), and any `resolution` but `Full`.
    - **The bar** (R2's protocol: Kodak, sRGB-encoded mosaics): within
      0.1 dB of R2's `ahd_median` (40.06 / 40.03 / 40.04 / 40.00 dB at RGGB /
      GRBG / GBRG / BGGR, against PPG's 33.76), held by
      `r2_ahd_is_the_reference` (by hand) as bit-identity to R2's outputs
      given sRGB's matrix. Not measured on the engine's linear white-balanced mosaics (by rule: a learned demosaic may replace the classic ones).
  - **the crop** (`Best`): LibRaw's default crop (`raw_inset_crops[0]`; unset is
    no crop), kept where it lies inside the active area (LibRaw shifts edges by
    up to the CFA period; a CR3's overhangs by a photosite). A crop wholly
    outside is refused.
  - **camera → linear PixlRGB** from the camera's colour (`colour`,
    [The camera's colour](#the-cameras-colour-srcrawprofilers)): the forward
    matrices and D50 where every calibration has one, else
    `inverse(rownorm(M(T) · PixlRGB→XYZ))`, `M(T)` the two three-colour matrices
    bracketing `T` weighted in inverse temperature (all on the nearer one
    outside — the DNG way; a camera format has LibRaw's one Adobe D65 matrix,
    and a camera missing from that table has none, refused by Scene and
    calibrate); the row normalisation puts a balanced neutral on D65.
  - **`denoise`**, on the upright frame: the grade's `Denoise` with PixlRGB's
    luma weights, on `sign(v)·√|v|` and squared back (variance-stabilising:
    shot noise grows with √signal; a bright sky goes to 0.63× of its noise
    instead of 0.90×).

  The frame is `Depth::F32`, described by PIXL's linear PixlRGB profile, not
  clamped anywhere. The develop's internal report (`RawReport`, returned by
  `raw::develop_sensor`; the `RawDevelop` node currently discards it rather
  than putting it in `NodeReport.detail`) carries the decoder (`"LibRaw
  0.22.2"`, `"PIXL DNG reader (DNG 1.7.1)"`), the white, each matrix's
  illuminant, temperature, weight and source, the multipliers, the matrix
  (`camera_to_working`), the colour path, the demosaic (`"PPG, Bayer RGGB"`,
  `"Markesteijn one-pass, X-Trans"`, `"cell means 3 × 3, X-Trans"`), the
  clipped photosites and what the highlight step changed, and the denoise's
  levels, reach in pixels and σ per band of each plane (`RawDenoiseReport`).

  **Measured** (`tests/raw_sensors.rs`, CFA DNGs written from a known scene):
  every Bayer phase and all 36 X-Trans shifts give a flat scene back to 4e-8 and
  a smooth one to a mean error of 1.9e-3 (PPG) / 1.5e-3 (Markesteijn); a
  per-position black with read noise leaves the shadows' mean at ≤ 1.1e-5 with
  49% of samples negative; 1 = 7 threads across X-Trans tiles; a synthetic CYGM
  sensor develops through its 4 × 3 matrix; a monochrome and a linear RGB DNG
  develop. The CR2's masked columns, scaled, average 3e-5 to 8e-5 with 38%
  negative (`tests/libraw.rs`).

  **Refused**: by `raw` — a four-colour or monochrome sensor, a linear DNG
  (§12), no usable matrix; by `raw.white_balance` — AsShot with no recorded WB,
  or a Stated white the camera cannot balance for; by `raw.white_balance.*` and
  `raw.denoise.*` — numbers out of range; by `resampler` — `Resampler::Ai`; by
  `enhance` — an enhance chain (the model paths clip to 0..1); by `raw` in
  `ImageAnalysis` (an analysis reads a graph image and states no raw mode);
  `Unsupported "raw scene develop"` — an RGB filter array that is neither
  Bayer nor X-Trans, a monochrome sensor, a linear frame.

### The mosaic denoiser (`src/raw/mosaic_denoise.rs`)

`RawMode::Scene.mosaic_denoise` runs a RAW denoiser (PMRID, Apache-2.0) on
the Bayer mosaic of the area the develop reads, after the scale and before
the white balance; Scene's wavelet `denoise` (if set) still runs after the
demosaic. In order:

1. The scaled mosaic is packed into R, Gr, Gb, B (one sample a 2 × 2 cell,
   any Bayer phase; a last odd row or column is left as it is).
2. Each plane's noise `variance = k·x + σ²` comes from `noise`: stated, a
   DNG's NoiseProfile (per colour, permuted with the planes), or measured
   (8 × 8 plane tiles clear of clip, each read from its samples less the
   mean of their four neighbours ÷ 1.25; per brightness bin of 32 with ≥ 16
   tiles, the 25th percentile ÷ `1 − 0.6745·√(2/64)`; a weighted line).
3. The planes are clamped into `0..=1` (counted), taken through the k-Sigma
   transform onto the model's anchor (`RawDenoiserRef.anchor`, PMRID's Reno
   10x at ISO 1600: `k` 0.96793, `σ²` 2.97945, white 959, × 256), run tiled
   on a frame-anchored grid, and taken back.
4. Photosites at or above clip keep their own value.

`bands::Plan.mosaic` then hands every band its rows of the denoised mosaic
in place of the sensor's, so bands and regions are the whole develop. The
whole area's mosaic is held as `f32` while it runs (96 MB at 24 MP), beside
the decoder's. The model sees only planes; `threads` changes no sample. A
caller's `ModelSession` whose `ModelRef` equals `raw.mosaic_denoise.model.model`
serves it (`model_load_ms` 0; `a_session_serves_the_mosaic_denoiser`). Tests: `tests/mosaic_denoise.rs`, the module's unit tests (the transform
against upstream's numbers, every Bayer phase, the estimator on a known
line).

**Measured (R1, `pmrid_against_the_wavelet_on_rawnind`, by hand):** RawNIND's
Canon ladders, 7 scenes, 4 crops of 512² a frame, PSNR against the ISO 100
frame after a shift and a per-channel line. None / the wavelet (0.6/0.5,
reach 0.03) / PMRID with `Measured`: ISO 1600 30.54 / 33.33 / **35.83**,
3200 27.11 / 30.18 / **33.38**, 6400 25.07 / 28.39 / **33.31**, 12800
21.93 / 25.29 / **30.61** dB. On fine texture (Bark) it ties the wavelet.
`Measured`'s `k` is within ~10 % of the GT pair's fit on most frames and
+25–45 % on the 500D, where it still wins by 2.5–3.6 dB. A 7D frame: 2.2 s
with PMRID, 2.9 s with the wavelet, 1.1 s with neither (Linux, CPU, 8 threads). **PMRID ships as a RAW option (2026-10-07)** (the
roster's `pmrid`); the wavelet stays.

### The learned demosaic (`src/raw/demosaic_model.rs`)

For raw **photos** only (Bayer and X-Trans), never video: its models saw no
video, and nothing holds them steady from frame to frame.

`RawMode::Scene.demosaic` is `Classic` (PPG, Markesteijn) or
`Model(DemosaicModel { model, cfa, input, output, tiling, encoding, noise })`, demosaicnet
(Gharbi et al. 2016, MIT; the roster's `demosaicnet-bayer` and
`demosaicnet-xtrans`; chosen by eye on R2's strips). `probe`'s
`SourceInfo::raw_cfa` says which filter a RAW has. In order:

1. The band steps run once over the whole area with `Rebuild::AsIs` (scale,
   the mosaic denoiser's answer if any, white balance, the highlight step:
   each band's own arithmetic), finding the largest sample, keeping one bit
   a photosite (above 4 or not) and counting the samples to be clamped.
   **Scale-to-fit:** `k = min(4, max(1, the largest sample))`, one constant
   for the area, so every banding and thread count gives the same `k`.
   White balance and a reconstructed highlight take samples past 1, and the
   model, trained on images, reads `0..=1`; dividing by `k` keeps their
   shape where clamping at 1 would flatten it.
2. The model's answer is made in bands of 4 cores (1792 padded rows for
   Bayer) as the develop asks for them (`Learned::row`), each band a part of
   the whole padded frame's tile grid (`run_tiled_part`), so it is the
   whole run's, bit for bit (item 77). Per band: the band steps run again
   with `keep` = the rows its windows read (item 55: the whole frame's
   arithmetic, the opposed inpaint's sums included); the samples ÷ `k`,
   clamped into `0..=1` (negatives, and past the cap the samples above 4),
   through the sRGB curve, into three planes (each colour's
   samples, 0 elsewhere) of the frame padded by 48 photosites a side, mirrored
   on the filter's phase, and on the top and left up to one period more so
   the model's pattern starts at the origin; run; cut back; the sRGB curve
   undone (not clamped) and × `k`.
3. **Past the cap only:** a pixel whose 3 × 3 (Bayer) or 7 × 7 (X-Trans)
   neighbourhood holds a sample above 4 (past four times white: blown, flat)
   takes the classic develop's value, exactly (the classic band run supplies
   it, and runs only then). The develop's model report states `k`
   (`input_scale`) and counts them (`above_scale_cap_pixels`).

**`DemosaicModel.encoding`** (required) says which arithmetic the
graph was trained through. `MosaicEncoding::Demosaicnet` is the above, byte
for byte, and what both roster refs state. `Curve { encoding:
ModelEncoding::Log { gain, peak } }` is for PIXL's own students: there is no
`k` (`input_scale` reports 1) and no sRGB curve; each sample goes through
the stated log curve (`enhance-ai.md`; odd, so a negative sample is kept and
not counted) and the answer through its way back, in `−peak..=peak`. The cap
is the curve's peak, of either sign: a sample past it is clamped and
counted, and its neighbourhood takes the classic develop's value as in step
3. A graph states its encoding in its metadata (`pixl.mosaic_encoding`, the
field's own JSON): a request that states another is refused by
`raw.demosaic.encoding` when the model loads, as is a `Curve` on a graph
that states nothing; the curve's numbers by
`raw.demosaic.encoding.encoding.gain`/`.peak`.

**`DemosaicModel.noise`** (required) says whether the model is told
the frame's noise. `DemosaicNoise::None` is the three colour planes alone
(`[1, 3, H, W]`): what both roster refs state. `Map { noise: MosaicNoise }` feeds a fourth plane (`[1, 4, H, W]`):
each photosite's noise standard deviation in the curve's units, as PIXL's
trainer makes it.

- **What the model reads, verified in the code:** the area's mosaic after
  the band steps, i.e. scaled (`(v − black) / (white − black)`, nothing
  clipped), the mosaic denoiser's answer if one ran, × the white balance's
  multipliers (the develop report's multipliers: the gains over their
  smallest, so the smallest is 1 and green usually is), then the highlight step
  (`Clip` clamps at 1.0 after the balance, `InpaintOpposed` rebuilds
  clipped photosites). A noise `variance = k·s + σ²` is stated on the scaled
  value `s` before the balance (`MosaicNoise`, as `mosaic_denoise` reads
  it), so for a photosite of colour `c` the model reads at `x`, multiplier
  `g`: `σ = g · √(k · max(x / g, 0) + σ²) · slope(x)`, `slope` the curve's
  derivative `gain / ((1 + gain·|x|) · ln(1 + gain·peak))`, 0 from the peak
  on (`Curve::slope`). It is made from the value the model reads, as the trainer
  makes it from the noisy value: a photosite the highlight step moved is
  told the noise of where it now stands. In `f32`, per photosite, reach 0:
  the mirrored margin's photosites are told their own.
- **`(k, σ²)` per plane** is `mosaic_denoise`'s resolution
  (`mosaic_denoise::plane_noise`): `Stated` (one pair for every plane),
  `DngNoiseProfile` (the file's pair per colour; both greens take green's),
  `Measured`, `MeasuredFloor` or `MeasuredGreenFloor`. A Bayer sensor has
  the planes R, Gr, Gb, B; an X-Trans sensor R, G, B.
- **`Measured` on X-Trans reads green alone**, from the filter's
  2 × 2 green blocks (`mosaic_denoise::measure_blocks`): a block
  `a b / c d` gives one contrast `(a − b − c + d) / 2`, which the scene's
  level and slope leave; tiles of 12 × 12 blocks (36 × 36 photosites) clear
  of clip, a tile's variance about its contrasts' own mean; 256 brightness
  bins holding at least 100 tiles, each bin's 2nd percentile (corrected for
  143 degrees of freedom); the weighted line through at least three bins
  spanning 0.01. Red and blue have no neighbour of their colour nearer
  than two photosites (same-colour lattices read the scene on X-Trans,
  measured), so they are told green's line: `(k, σ²)` are in
  sensor units before the balance, where the filter over a photosite does
  not change them. The report's G carries the fit, R and B `fit: None`.
  Read 288 photosite rows at a time, tiles in the whole mosaic's order
  (`x_trans_noise_is_read_from_greens_blocks_and_in_bands_as_whole`, to
  the bit). A filter that is neither Bayer nor X-Trans is refused.
- **`MeasuredFloor` is `Measured` with `σ²` also read near black: two readings the caller chooses between, differing in `σ²`
  alone.** `Measured` gives the line's own `σ²`, held at 0 where the line
  puts it below; for the mosaic denoiser and for a noise map alike. `MeasuredFloor` reads the
  same tiles and the same line, **the same `k` to the bit**, and a `σ²`
  that is never less. Either is accepted in either place
  (`raw.mosaic_denoise.noise`, `raw.demosaic.noise.noise`); the report
  says which was read (`"measured"`, `"measured, with the floor"`).
  Why the floor: the
  line is led by its bright bins, and anything that bends the noise upward
  there (texture, the sensor's response non-uniformity) steepens it and
  pushes its own `σ²` under 0, where it is held: the model is then told
  a deep shadow holds almost no noise. So under `MeasuredFloor` flat tiles
  under 1/32 of the range also go into finer bins (Bayer: 1/1024 wide, 16 tiles a bin;
  X-Trans: its line's 1/256, 100 tiles), and over the four darkest such
  bins the floor is the tile-weighted mean of the bin's quiet edge (the
  line's own quantile and correction) less `k` times its brightness
  (`mosaic_denoise::floor`). `σ²` is the larger of the line's own and the
  floor, never under 0; **`k` is the line's, to the bit**. The floor can
  only raise `σ²`, the cheap side (a noise stated too low costs 1 to 5 dB
  from ISO 1600, one 40 % too high at most 0.3), and a
  floor read from a frame with no deep shadow shows only below the levels
  that frame holds. Per plane: each plane's line then meets its own
  darkest tiles. `NoiseFit::floor_tiles` says how many tiles the floor
  stood on (0: the line's own `σ²` stood, and always under `Measured`);
  under `MeasuredFloor` `sigma2_held_at_zero` is left for a frame whose
  line and dark tiles both read no floor.
- **`MeasuredGreenFloor` is `MeasuredFloor` read from green
  alone, its line told to red and blue, as X-Trans's is.** On a Bayer
  mosaic each bin holds Gr's and Gb's tiles together (Gr's sum plus Gb's,
  Gr's variances then Gb's: each plane's own are added in the same order
  whatever the banding, so the pair is too, `measuring_in_bands_is_measuring_the_planes_whole`),
  one line is drawn through them by a plane's rules (16 tiles a bin, the
  25th percentile, three bins spanning 0.05) with `MeasuredFloor`'s floor,
  and all four planes are told it. A frame is refused only when green has
  no line (`the green planes have …`), where `Measured` and
  `MeasuredFloor` refuse a frame any one plane cannot be read from (a
  photo with little flat blue or red: 3 of 41 Rebel SL2 frames). The report's Gr and Gb carry the (same) fit, R and B
  `fit: None`; `noise_from` is `"measured from green, with the floor"`. On
  an X-Trans mosaic it is `MeasuredFloor`, to the bit (green is all
  either reads). `MeasuredFloor` and `Measured` are unchanged, refusals
  included. **Stating the reported line back** (`Stated { k, sigma2 }`
  with the reported `f32`s) **tells the model the same noise, to the
  bit**: under `MeasuredGreenFloor` every plane holds one line, so one
  stated pair is the whole reading
  (`a_frame_blue_cannot_be_read_from_is_read_from_green`). The roster's
  `pixl-demosaic-v1-bayer` and `-xtrans` refs state it.
- **Which reading for which model (measured; RawNIND's 16
  held-out Bayer scenes, 81 noisy frames, PSNR in dB, `Measured` →
  `MeasuredFloor`; `k` identical on every plane of every frame, `σ²` rose
  on 66 frames and fell on none).** PIXL's Bayer teacher (step 300,000)
  takes the floor: ISO 200 40.79 → 40.79, 400 40.26 → 40.27, 800 39.71 →
  39.75, 1600 38.04 → 38.08, 3200 35.83 → **36.06**, 4000 38.42 → 38.42,
  6400 35.83 → 35.88, 12800 33.20 → 33.23; no band lost more than 0.01,
  and a 500D frame's deep shadow went from 34.37 to 37.39 dB. PMRID is
  mixed, which is why `Measured` kept its reading: with demosaicnet
  ISO 200 36.53 → 36.42, 400 38.20 → 38.16, 800 38.54 → 38.51, 1600
  37.06 → 37.02, 3200 34.68 → **35.09**, 4000 35.50 → 35.36 (one frame),
  6400 33.70 → 33.76, 12800 30.60 → 30.77 (with the classic demosaic each
  band's change is the same to 0.03 dB). **A host of PMRID gains 0.06 to 0.44 dB from
  about ISO 3200 by stating `MeasuredFloor` and loses 0.03 to 0.11 dB at
  ISO 1600 and under**; PMRID told a floor smooths a clean file a little
  more. The X-Trans teacher on `stairs`: ISO 5000 40.25 → 40.35, the rest
  within 0.02.
- **Below black.** `raw_scene::scale` subtracts black and clips nothing,
  for LibRaw's files and DNGs alike, so either reading sees a photosite under
  black as a negative, as a sensor's noise about black is. Whether a file
  holds such photosites is the camera's doing: one that stores nothing
  under its black level piles them at exactly 0, and a dark tile's noise
  then reads low. A tile with more than 1 in 16 of its samples at exactly
  0 and none below stays out of the floor's bins (it still counts in the
  line's, as before), so the floor is read from the darkest levels the
  file holds whole; a floor read low is still the safe side of the larger
  of two.
- **A measured noise (either reading) reads the whole area, never the
  region or a band**: the
  area's scaled mosaic before the balance (the denoised one when a mosaic
  denoiser ran, so it is the noise of what the model reads), 256 photosite
  rows at a time with one plane row of neighbours each side
  (`measure_banded`), the same tiles and sums in the same order as the
  planes held whole (`measuring_in_bands_is_measuring_the_planes_whole`,
  to the bit); it holds no second copy of the mosaic. A mosaic denoiser's
  own measuring is unchanged (it holds the mosaic it denoises).
  `DngNoiseProfile` after a mosaic denoiser states the sensor's noise, not
  what the denoiser left: the caller's to judge, as every pairing is.
- **The report:** `DemosaicModelReport::noise_from` (`"stated"`, `"the DNG's
  NoiseProfile"`, `"measured"`, `"measured, with the floor"`, `"measured
  from green, with the floor"`; `None` without a map) and `noise_planes`
  (each plane's `k`, `σ²` and, measured, its fit: `MosaicPlaneNoise`, the
  mosaic denoiser's own shape).
- **Refused:** `raw.demosaic.noise` for `Map` with
  `MosaicEncoding::Demosaicnet` (demosaicnet takes no noise input; before a
  model loads), and when the model loads for a graph held to another input:
  it states `pixl.mosaic_noise` in its metadata, `"Map"` or `"None"` (PIXL's
  exporter writes it; a graph that states nothing reads none), and its input
  declares 4 planes or 3. `raw.demosaic.noise.noise.k` / `.sigma2` for a
  stated noise's numbers; `raw.demosaic.noise.noise` for a file with no
  NoiseProfile, a frame whose noise cannot be read, and a measured noise
  on a filter that is neither Bayer nor X-Trans.
- **Held by** `tests/raw_demosaic_noise.rs` (the plane read back through a
  graph that answers it, against the trainer's formula; 1 thread = 8; a
  region is the cut; `Measured` in a region is the whole frame's, to the
  bit; every refusal) and `src/raw/demosaic_model.rs`
  (`a_noise_map_reaches_the_model_as_the_trainer_makes_it`,
  `bands_are_the_whole_run_with_a_noise_map`: items 55 and 56).
- **The noise read by itself: the `RawNoise` graph node
  (`RawNoise { request: RawNoiseRequest { source, crop, dng_opcodes, noise,
  threads, cancel, limits } }`, output `Measurement(RawNoiseReport)`).** It
  opens the RAW as a develop does (`raw::with_sensor`: PIXL's DNG reader
  with the opcode lists as stated, LibRaw otherwise), takes the area a
  `Scene` develop with the same `crop` reads, and reads it as a noise map
  does (`raw_scene::scale`, band by band, no mosaic denoiser), so each
  plane is that develop's `noise_planes` entry to the bit
  (`the_noise_read_by_itself_is_the_develops`, Bayer and X-Trans, every
  measured reading, 1 thread = 8). `RawNoiseReport { cfa, area,
  noise_from, planes, read_ms }`, each `RawPlaneReading { plane, noise,
  unread }`: a plane without a line carries `unread` (why: its flat
  tiles, or green's for a plane told green's line) and the node is **not
  refused for it** (`mosaic_denoise::plane_readings`, of which
  `plane_noise` is the refusing form). Refused by `noise`: `Stated` (not
  read from the frame), `DngNoiseProfile` on a file with none, a filter
  that is neither Bayer nor X-Trans; by `threads`, `limits`, and the cap
  from the header. It runs no mosaic denoiser: a develop with one reads
  what the denoiser left. The engine keeps no table of cameras' noise: a host that wants one fills it from this node.
- **A region of a model develop runs only its windows.**
  The graph plans the render's rectangle backwards from the requested
  output through every node's reach ([graph.md](graph.md#planning-order-planrs)):
  a region's context, grown by retouch's `RetouchGeometry::needs` and the
  lens's warp, taken back through framing's orientation. `RawDevelop` at
  `RawResolution::Full` asks its frame's size and runs only the windows of
  the whole area's grid that reach the planned rectangle (`raw_scene::CutFor`,
  `Learned::cut`), each summed as the whole run sums it; the classic develop
  past the cap runs only those rows (item 55). Everything that measures stays
  whole-frame: `k`, the above-cap map, the counts and a measured noise. The
  rest of the frame is left 0 and cut away, so **the region is the full
  render, cut, to the bit** (`a_region_runs_only_the_models_windows_under_it`:
  framing's Rotate90 and a lens, 1 thread = 8). A develop whose input
  rectangle misses the plan is `Invariant` naming `nodes[<uid>]`, never a
  wrong pixel. With `denoise` or a chain the develop stays whole;
  `DemosaicModelReport::tiles` counts the passes made and `frame_tiles` a
  whole develop's: equal without a region. The develop's report counts what
  the rows developed changed. Playroom counts 108 passes for a 24 MP CR2's
  frame and about 6 under a 1:1 view (E66); the time saved is not measured
  here.
- **The round trip** (gate G1, by hand): a script in PIXL's training code exports a checkpoint and writes PyTorch's answer for one mosaic;
  `the_exported_graph_through_the_engine_is_the_trained_net` develops it
  through `convert` and holds every pixel to it. The exported graph reads
  the engine's planes: the colour planes are summed into the mosaic inside
  it, and the tensor is moved so the *trained* pattern (RGGB; dcraw's
  X-Trans tile) starts the net where the engine's (`G R / B G`; item 77)
  starts the window.

4. The rest is the classic path's, pixel for pixel: the clip after the
   demosaic, camera → the working space, placed upright.

Refused: `raw.demosaic.cfa` (the model's filter is not the file's, read once
the file is open), `raw.demosaic` (`resolution` other than `Full`; an area
under 52 or 60 photosites a side), `raw.demosaic.tiling` (windows off the
period), `raw.demosaic.model`/`input`/`output`; an ONNX model without the
`enhance` feature is `NotImplemented`. A caller's `ModelSession` serves it
(`raw.demosaic.model` is one of `model_uses`). Held by
`tests/raw_demosaic_model.rs` and the module's unit tests; R2's harness by
hand (`r2_engine_demosaicnet_is_the_harness`).

**How it was chosen (2026-10-07).**
The first version clamped at 1 and gave the classic value near any sample
at or above 1 (a fixed rule). On a red sofa that left a patch of
PPG's grain inside the model's smoother surround; it was retired. Scale-to-fit replaced it, chosen by eye on the sofa; the cap at 4 is a guard (a sun in
the frame would make `k` 10–50 and darken everything the model sees).
Measured:

- Kodak (24 photos, four Bayer phases), CPSNR: demosaicnet as published
  42.07 dB; in the engine 42.08 at `k` = 1, **42.00 at ÷ 2.2** (the sofa's
  `k`), **41.76 at ÷ 4** (the cap).
- The sofa, 94b's speckle metric against the same pipeline's `Unclipped`
  render: 0.0000 % (the classic demosaic's own: 0.0000 %). Against the
  classic demosaic's render, a reference that scores any other demosaic's
  noise, the figures were 2.19 % (the rule) and 4.09 % (scale-to-fit); that
  bar was replaced as invalid across demosaics.
- 24 MP (`raw_test.CR2`), Linux CPU, 8 threads: Classic 1.3 s, Model 19.2 s
  (the model 17.2 s).
- The same photo on the Mac runner (M2 Pro 16 GB; `mac_timing.rs`,
  `demosaicnet_on_the_mac`, 2026-10-07). M1 8 GB speed is unmeasured.

  | Demosaic | wall | model | load | passes |
  |---|---|---|---|---|
  | Classic | 0.7 s | — | — | — |
  | Model, CPU, 8 threads | 36.5 s | 34.6 s | 0.6 s | 168 |
  | Model, CoreML static `CpuAndGpu` (512²) | **5.8 s** | 4.0 s | 0.3 s | 168 |

  CoreML's answer differs from the CPU's by at most 5e-6 in linear light
  (printed `0.00000` at five decimals; the test now prints `{:e}`).

**Memory:** one band of the mosaic, of the model's input and of its answer,
and the 1-bit map. The whole-area run would have held the padded planes and
the answer whole (about 1.2 GB each at 100 MP), over `raw_memory.rs`'s 2 GB,
so it was banded from the start; the first banded version still held the
area's mosaic as `f32` (400 MB at 100 MP) and peaked at 2452 MB on the GFX
100S (2026-10-07), so each band now makes its own rows of it. Band edges
lie mid-core: a window row reaches across each edge and runs for both
bands (about a quarter more passes than one band). Each band's rows cost a
pass of the band steps over the area (`Plan::bands` walks every band;
skipping the unkept ones would change a region's counts).

### The camera's colour (`src/raw/profile.rs`)

DNG 1.7.1 chapter 6. `RawMode::Develop` and `Scene` take `colour:
CameraColour`, required: `Container` (the
file's own: LibRaw's table, one Adobe D65 matrix, for a camera format; a DNG's
ColorMatrix 1–3, CameraCalibration where the signatures match, AnalogBalance
and ForwardMatrix 1–3), `Stated(CameraProfile { illuminants: 1–3 ×
ProfileIlluminant { light, color_matrix, camera_calibration, forward_matrix },
analog_balance })`, or `Pixl { version }`, PIXL's own fit for the body
([PIXL's camera database](#pixls-camera-database-srcrawdatabasers-datacamera-colour)).
`RawMode` is not `Copy`.
- **The maths** is on `CameraProfile`. Calibrations are weighted in inverse
  temperature at the white, and the white is found through the colour matrices
  either way (`raw_scene::white_of_neutral`), so `as_shot_white` never moves
  with the path.
- **The forward-matrix path**, taken when every calibration has a forward
  matrix: each FM row scaled so the camera's (1, 1, 1) lands on D50 (the SDK's
  `NormalizeForwardMatrix`), FM and CC weighted like the colour matrices, then
  `FM · diag(1/r) · (AB·CC)⁻¹ · diag(n)` with `r = (AB·CC)⁻¹ · n` — the spec's
  `FM · D · (AB·CC)⁻¹` on balanced values — then Bradford D50 → the output's
  white and into its primaries (`profile::forward_to_rgb`). Develop with no
  recorded neutral uses (1, 1, 1).
- **The colour-matrix path** otherwise: `raw_scene::camera_to_rgb`, the code
  every develop ran before, bit for bit (item 69: it white-balances in the
  camera's own space).
- **Reported**: the develop's colour path (`ColorMatrix | ForwardMatrix`)
  and each `RawMatrixWeight::source` (`"LibRaw 0.22.2's table"`,
  `"ColorMatrix2 · CameraCalibration2 · AnalogBalance; ForwardMatrix2"`,
  `"stated illuminants[1]: …"`, `"PIXL camera colour v1 (<camera>), <light>:
  …"`).
- **`SourceInfo::camera_profile`** (`profile::public`) is `Container`'s profile
  in those terms. Stated back it develops byte for byte as `Container`, because
  a stated profile is baked by the reader's own arithmetic (`profile::bake`;
  item 68): every fixture with a colour profile holds that in Develop and Scene
  (`a_files_own_profile_stated_back_develops_as_the_file_does`).
- **Refused** by `raw.colour…`, before a byte is read: 0 or more than 3
  calibrations, an unknown light beside others, a chromaticity off the diagram,
  two calibrations at one temperature, a non-finite or singular colour matrix
  or calibration, a forward matrix with a non-finite entry or a row summing to
  ≤ 0, forward matrices on some calibrations but not all, a non-positive analog
  balance; at the develop, a stated profile on a four-colour sensor
  (`raw.colour`). On a monochrome sensor a stated profile has nothing to act
  on.
- **Byte-identity**: every RAW fixture's develops hashed before and after Pass
  66 are identical but for the two Adobe lossy DNGs (the only fixtures with
  ForwardMatrix), which now take the forward path.
- **Tested** (`tests/dng.rs`): a synthetic two-illuminant DNG with FM, CC, AB
  and an off-white neutral develops within 1e-5 of the spec written out in the
  test; a grey in the neutral's proportions comes out white; 1 = 4 = 7 threads;
  FM on one calibration of two is not taken; a stated profile refused by
  field. Unit tests hold the spec form to 1e-12.
- CLI: `--raw-colour <profile.json>`, `probe --profile-json`.

### DNG camera profiles (`src/raw/dcp.rs`)

`read_camera_profile(bytes) -> DcpProfile` reads a `.dcp` (TIFF structure
with the magic `IIRC`/`MMCR`, accepted on this path alone:
`Tiff::parse_dcp`): ProfileName, UniqueCameraModel,
ProfileCalibrationSignature, ProfileCopyright, ColorMatrix1–3 with
CalibrationIlluminant1–3 (IlluminantData for 255) and ForwardMatrix1–3 into
`camera: CameraProfile` (`analog_balance: None`, no CameraCalibration),
ProfileHueSatMapDims/Data1–3, ProfileLookTableDims/Data, both encodings,
ProfileToneCurve and BaselineExposureOffset. Pure; never compared with a
camera (the host compares `unique_camera_model`). A file that is not a DCP,
holds no ColorMatrix1 or a malformed part is refused by `bytes`, naming the
part. Node: `readCameraProfile(buffer)`.

`CameraColour::Dcp(Box<DcpProfile>)` states it whole (stated data: a recipe
reproduces without the file):
- **The matrices** develop as `Stated` does, with the file's own
  AnalogBalance (`camera.analog_balance` refused unless `None`): a DCP
  without tables is `Stated(camera)` to the bit on a file with none
  (`tests/dcp.rs::a_dcp_with_only_matrices_develops_as_the_same_matrices_stated`).
  Three-colour sensors only (`raw.colour`).
- **The tables** (`RawMode::Scene` only; `raw.colour` under `Develop`) run in
  the develop straight after the camera → working matrix, per pixel, in linear
  ProPhoto D50: the HueSatMap (one per calibration weighted entry by entry
  with the matrices' own weights at the white, `raw_scene::weights_of`; one
  alone at every white), then the LookTable, each in its value encoding
  (`Srgb`: indexed by `srgb(v)`, `v' = srgb⁻¹(srgb(v) × scale)`). A negative channel is kept. An all-identity table is not run, and a
  colour no entry changes keeps its bits (item 15). After a table the frame
  has no camera planes (`ChannelPlanes::Camera` refused by its field).
  The profile-tables report names what ran and the weights. DNG puts the
  exposure ramp between the two tables; PIXL's Scene frame has none there.
- **The tone curve** runs on the master where `master.look` runs (after
  retouching, before the grade; `look_pixels` counts it, the look's guard
  holds it), DNG's RGB tone on the colour clamped to `0..=1` with only the
  change added, so light above white keeps what the curve leaves. Needs
  `ColourPolicy::Master` with `headroom: false` (`raw.colour.tone_curve`
  otherwise: DNG's curve ends at white) and `look: Colorimetric`
  (`colour.look`). A curve that is the identity on `0..=1` is not run.
  The `MasterLook` node's detail names it.
- **A hand-built graph is held to the same**: `RawDevelop` refuses what a
  request's checks would (`mode.colour`; DCP tables under `Clamped`), and a
  `tone_curve` it cannot run (`mode.colour.tone_curve`: state it as
  `MasterLookKind::ProfileTone`); `RawDecode` checks its resolution.
- **Not applied**: ProfileEmbedPolicy, DefaultBlackRender. Adobe's `.xmp`
  profiles are not read (DCP only).

#### BaselineExposureOffset is the host's to add (a behaviour difference)

Adobe's renderer adds a profile's BaselineExposureOffset (stops) to the
exposure; **PIXL does not**: it reads it into
`DcpProfile::baseline_exposure_offset` and leaves it there, since an
exposure is the caller's to state (a host adds it to the exposure it
states, a grade's `Primary::exposure` for one). A host that forgets renders a DCP that states
one brighter or darker than Adobe's by exactly that many stops. Read back by
`read_camera_profile` (`src/raw/dcp.rs` unit tests;
`tests/dcp.rs::a_dcp_file_reads_into_the_profile_it_holds`), checked finite
(`raw.colour.baseline_exposure_offset`), otherwise never used.
- **The master cache**: `raw` is a cache setting, so a changed profile is a
  stale cache; the tone curve runs after the seam from the request.
- **Tested**: `src/raw/dcp.rs` (a DCP written in the test reads back whole in
  both byte orders; refusals by part; every truncation), `src/raw/look.rs`
  (identity tables and curves, the sRGB encoding), `tests/dcp.rs` (a
  synthetic DNG, each checked pixel by pixel against the arithmetic written
  out in the test from DNG 1.7.1, on the master's grade input: Dcp = Stated
  without tables; identity tables bit-exact; two different HueSatMaps blended
  at the report's weights, the same bits with the calibrations listed the
  other way round and at any thread count; a hue-turning HueSatMap then an
  sRGB-encoded LookTable; the tone curve on an SDR master, at any thread
  count, a region the full render cut; refusals by field; a written `.dcp`
  read and compared, BaselineExposureOffset included).

### Measuring the camera's colour (`tools/colorfit`, `tests/colour_accuracy.rs`)

The spectral harness. `tools/colorfit` is a dev-only crate (a path
dev-dependency, `publish = false`, not a listed member); only matrices fitted
with it ever reach the engine.
- **The data** (`tests/colour/fetch.sh`, SHA-pinned, git-ignored, cached in CI;
  provenance in `tests/colour/README.md`): rawtoaces-data at `e9b8503`
  (Apache-2.0: measured sensitivities, the 190 training reflectances, ISO 7589
  studio tungsten, the CIE 1931 observer under CC BY 4.0); the CIE's
  open-access daylight, LED and fluorescent tables (10.25039/CIE.DS.w7zunnny,
  .vgssnyfg, .ukaymjdn) — the CIE states **CC BY-SA 4.0** in each dataset's
  metadata; settled: used as facts and credited by DOI and
  "CC BY-SA 4.0" (`colorfit`'s crate doc, the test README, THIRD-PARTY-NOTICES),
  the fitted matrices are PIXL's; Sharma, Wu and Dalal's 34 CIEDE2000 pairs.
- **The maths** (`colorfit`): SPDs on a 380–780 nm / 5 nm grid (linear
  resampling, never extrapolated); A from Planck at 2848 K; the D series from
  S0/S1/S2 with M₁/M₂ rounded to three decimals as the CIE does; CIELab with
  exact ε/κ; CIEDE2000 as Sharma et al.; Bradford. Held: the 34 pairs to four
  decimals; A, D50, D65 at the CIE's xy to 5e-5; D65 from components = the
  CIE's table to 8.5e-4; each CIE table checked as its metadata checks it (F2's
  and F11's xy are printed, not held: the CIE sums at 1 nm).
- **The harness** (`colorfit::harness`, `colorfit::dng`): a synthetic sensor
  shoots the 190 patches and a perfect reflector under a light (exposed to 0.9
  of range), written as a CFA DNG (RGGB, 16 px cells, black 4096,
  AsShotNeutral the reflector's response, the matrices in DNG's tags); `Scene`
  develops it (AsShot, Unclipped) and each cell's centre is read. The reference
  is the patch's XYZ under the light, Bradford-adapted to D65, in CIELab
  against D65; every fifth patch is held out (38 of 190).
- **Exactness.** A camera that sees as the observer does: its closed form is
  the reference to 1e-13 ΔE under every light, and the engine is that closed
  form to 2.4e-5 (0.04 through 16-bit samples); every baseline render is held to
  the colour-matrix path's closed form to 1e-3, so the table measures matrices,
  not the harness.
- **The baseline**: one ColorMatrix per body fitted under D65 alone
  (`harness::d65_baseline`) and LibRaw's own Adobe matrix, under eight lights,
  on four bodies. Under D65 the fit's held-out mean is 1.81–1.91; **under
  tungsten both miss by far** (mean 3.2–4.4, p95 5.3–8.4) — the D65 limitation
  the colour epic exists for, which the test holds (D65 mean < 2; tungsten mean
  > 3, p95 > 5). LibRaw's Adobe matrix is worse than the fit under daylight and
  tungsten but better under LED and fluorescent light (F2 on the Sonys: 1.64
  against 3.54). The fitter holds "never worse" against LibRaw's matrix, per light.

### Fitting the camera's colour (`tools/colorfit/src/fit.rs`)

The fitter, written from the Academy's P-2013-001 §4.7, not ported from
rawtoaces.
- **Per light** (`fit::Training`): the response to the 152 training patches
  divided by the perfect reflector's (white = (1, 1, 1)); targets are the
  patches' XYZ under the light, Bradford-adapted to D50 (DNG's PCS).
- **The fit** (`fit::minimise`): a 3 × 3 forward matrix with every row held to
  the white (6 free parameters), started from Finlayson and Drew's
  white-preserving regression (`fit::regression`), minimising the mean
  CIEDE2000 against D50 by Nelder–Mead (Lagarias), restarted until a restart
  gains under 1e-12, at most 12 runs.
- **The colour matrix is derived, not fitted**: `CM = diag(n) · FM⁻¹ ·
  φ_Bradford(W_L → D50)`, so the light's white lands exactly on the neutral
  (item 70). `fit::Calibration` holds both: one illuminant of a
  `CameraProfile`.
- **The third calibration** (`fit::third`): one FM fitted on F2, F11 and
  LED-B3 together (near 4100 K), its CM for F2's white, stated as
  CoolWhiteFluorescent (4150 K).
- **Exact**: a camera whose sensitivities are a linear combination of the
  observer's gets its FM and CM back to 1e-14
  (`the_fitter_gives_a_colorimetric_camera_its_own_matrices`).
- **Today's colour** (`colorfit::libraw`): the vendored `colordata.cpp` read as
  LibRaw's `adobe_coeff` walks it; `libraw::BODIES` names each camera's LibRaw
  model (no entry for the ARRI D21, Insta360 X5, L2D-20c); on the six fixtures
  with a matrix the result is `probe`'s profile exactly.

**The sweep** (`every_body_fitted_under_a_and_d65`): all 52 bodies
rawtoaces-data measures, each body's A + D65 profile through the engine under
the eight lights beside LibRaw's Adobe matrix (the engine is the closed form to
4.5e-5 ΔE).
- **The admission bar** (2026-10-03):
  - held-out mean ≤ 2 under A and D65, and p95 ≤ 4 under D65. A's p95 is
    reported, and gated again (≤ 4) once the per-camera accuracy table lands;
  - never behind today's colour on the held-out mean, under any light;
  - a body behind only under LED or fluorescent light gets the third
    calibration first;
  - a body behind under LED-B5 alone (6600 K, which DNG's choice by
    temperature hands to the D65 calibration) by ≤ 0.6 is admitted, with
    its LED-B5 numbers reported. A host can choose `Container` for
    LED-lit work;
  - a body with no Adobe matrix is held to the bar alone.
- **Admitted, 46** (the test pins the lists): 22 on A + D65; 17 with the third
  calibration (XTi, 100D, EOS M, D3300, D5300, D7000, D800E, D810, GX9, α7 III,
  α7 IV, α7R II, α7R III, α7R IV, α7S II, α7S III, α9); 7 with it, behind
  under LED-B5 by 0.10–0.55 (1D X II, 200D, 5DS, 5D III, 5D IV, D850, RX100
  IV).
- **Left on `Container`, 6**: the S90 (A mean 2.69), the GFX 100, X-T3 and X-T4
  (A mean 2.12–2.18), the L2D-20c and the D200 (D65 p95 4.19 and 4.26).
- **Against today's colour** (49 bodies with a matrix): held-out mean better by
  a median 2.31 under A and 1.07 under D65.
- **A's p95** is 2.75–7.96 (median 4.29), over 4 for 34 bodies; minimising ΔE²
  or ΔE⁴ lowers it by at most 0.5. That is the limit of a 3 × 3; the per-camera table is the fix.

**The cross-check** (`rawtoaces_fits_every_camera_alike`,
`tools/colorfit/rawtoaces/`): rawtoaces 2.2.2's own solver on the same cameras,
chart and observer (`run.sh` in a throwaway container; `idt.json` committed).
colorfit's held-out mean is never above rawtoaces' (0.003–3.1 lower); where
rawtoaces' white enters at Y = 1 the renders lie within a mean ΔE2000 of 1.24
(asserted < 1.3). **rawtoaces scales the light by the highest-peaked channel**,
so when green is not that channel its white sits at `g ≠ 1`
(`rawtoaces_white_scale`: five Nikons, the D5100, the ARRI D21); the test pins
those cases; reporting upstream is open.

**The per-camera data** (`colorfit cameras <data dir> <colordata.cpp>
<out.json>`, ~12.5 MB, regenerable, not committed), kept for PixlRGB's gamut
and the per-camera table: sensitivities, raw responses and neutral under every
light, the A, D65, D50 and third calibrations, where each puts each 5 nm band,
LibRaw's matrix. `colorfit lights <data dir> <out dir>` writes the eight lights
in rawtoaces-data's format.

### PIXL's camera database (`src/raw/database.rs`, `data/camera-colour/`)

`CameraColour::Pixl { version }` develops a RAW with the
profile PIXL fitted for its body, from the named version of the database.
- **The file.** `data/camera-colour/v<N>.json`, written by `colorfit database
  tests/colour data/camera-colour` from the pinned data and the decisions in
  `tools/colorfit/src/database.rs` (`REFUSED`, `WITH_THE_THIRD`,
  `BEHIND_UNDER_LED_B5`, `EXIF_NAMES`). The engine embeds every version
  (`include_bytes!`) and parses it on each call that needs it (serde_json, no
  longer optional). Before a release that touches it, write the newest again: not a byte
  may differ. **A version is frozen once committed** (item 75): the engine pins
  each file's SHA-256 (`every_version_is_the_file_it_was`), so a new fit, other
  data, another name or layout is a new version beside the old.
- **v1** holds 46 bodies (the 52 less the fitter's six, listed with reasons under
  `not_held`): A and D65 calibrations, and for 24 bodies the third
  (CoolWhiteFluorescent), each a ColorMatrix and ForwardMatrix rounded to 10⁻⁶
  with its fit's training and held-out ΔE2000; the spectral file and its
  SHA-256; the names it is matched by; for the seven admitted behind under
  LED-B5, both LED-B5 means.
- **The profile** is the entry's calibrations with the file's own
  AnalogBalance (`profile::pixl`), through `stated`, so it takes the
  forward-matrix path. On a chart DNG holding the entry in its own tags, `Pixl`
  is `Container` bit for bit (`a_dng_is_found_by_its_make_and_model`).
- **Matching is by name, exactly** (`CameraName { form, make, model }`, trailing
  NULs and spaces trimmed, nothing else): a camera format by LibRaw's
  `normalized_make`/`normalized_model` (one name per body; held to LibRaw's
  source by `every_libraw_name_is_one_libraw_gives`); a DNG by IFD0 Make and
  Model (`Dng::camera_name`), only names a real file shows (the four fixture
  bodies, Adobe's 5D Mark III DNG, a Mavic 2 Pro's L1D-20c). A file no entry
  names, or naming no camera, is refused by `raw.colour`, naming the camera
  (`refuse_unheld`, before a photosite is decoded); an unknown version by
  `raw.colour.version` at `validate`. It never falls back to `Container`: the
  caller chooses that. Unreachable in v1: the ARRI D21 and the Insta360 X5.
- **`probe`** fills `SourceInfo::camera_colour` for every RAW with a name:
  `CameraColourInfo { form, make, model, pixl_versions, pixl_camera,
  as_shot_white }`, the white through the newest version's calibrations (what
  `AsShot` develops with under `Pixl`; `SourceInfo::as_shot_white` stays the
  file's own). Playroom's default: `Pixl` when a version
  holds the camera, `Container` otherwise, named on every request.
- **Measured** (`tests/colour_accuracy.rs`): the four fixture bodies found by
  LibRaw's names, Adobe's 5D Mark III DNG by its own, the Df refused by name;
  Scene's white is probe's to 0.5 K; as-shot whites move (R5 3671 → 3327 K);
  on the chart PIXL finds A's and D65's white exactly and D50's within 0.0005
  in xy, where LibRaw's Adobe matrix is off by 0.014–0.025 (10–18% warm); real
  black and white levels move no held-out mean by 0.01.
- CLI `--raw-colour pixl:<version>`; `probe` prints a `pixl colour` line (`SourceInfo.camera_colour`).
- **Credits**: `data/camera-colour/NOTICE.txt` and rawtoaces-data's Apache-2.0
  text are in every package's THIRD-PARTY-NOTICES.txt. The matrices are
  PIXL's fits.
- **Per camera**, what each fit measured is in
  [camera-colour-accuracy.md](camera-colour-accuracy.md).

**What LibRaw is not asked to do, refused by name** (`Unsupported "raw
decode"`, `raw::sensor::refuse_unsupported_frames`, before any photosite is
decoded): a Foveon sensor; a Fujifilm SuperCCD (45°) layout; a Phase One IIQ
(its per-column black and sensor calibration are not applied yet); sRAW/mRAW;
floating-point samples (LibRaw would requantise them); a compression LibRaw has
no decoder for. LibRaw never sees a DNG outside its tests (item 48).
**A file holding several frames** (pixel shift, burst, dual pixel, `raw_count >
1`) is `Unsupported "raw frames"`: never reduced to its first frame silently
(the embedded preview still works, and `Encode::Dng::index` names a frame; the
EOS R5 dual-pixel fixture's frames each go to a DNG and develop, index 2 is
`encode.index`). LibRaw's error codes map to `Unsupported "raw decode"`
(`FILE_UNSUPPORTED`), `InvalidRequest "encode.index"` and `Decode`; a decode
that met corrupt data (`LibRaw::error_count`) is a `Decode` error. **A file cut
short** is a `Decode` error ("the file ends before its image data does"):
LibRaw's Panasonic and Olympus loaders develop stale buffer bytes from a missing
tail, so the shim hands LibRaw its own stream (`CountingStream`, item 57) and
`unpack` refuses one that asked for more than 64 KiB past the end
(`PIXL_RAW_TRUNCATED`; whole files ask for none but the E-410 ORF's 818 bytes;
`tests/libraw.rs`).

**Cancelling inside `unpack`** (E6). A request's token reaches into
LibRaw's decode: `raw::unpack` hands it to `Handle::unpack`, whose scoped
watcher (5 ms) calls the shim's `pixl_raw_cancel` once it is set. That raises
LibRaw's own flag (`setCancelFlag`; its dcraw-derived decoders read it between
rows through `checkCancel`) and the shim's, which its progress handler answers
at unpack's stage boundaries; unpack fails with `LIBRAW_CANCELLED_BY_CALLBACK`
and the call is `Cancelled { stage: "decode" }`. CR3 (crx) and Fuji's
compressed RAF decoders never read the flag, so they finish their unpack
first. A token already set when unpack starts is raised on the calling thread
before LibRaw runs (no watcher), so unpack stops at its first stage boundary
on every run. No LibRaw work follows unpack (the engine develops the mosaic
itself; `dcraw_process` is never called). Without a token nothing is watched; a watched unpack the token never
stops decodes the same photosites (`raw::libraw::tests`, on
`tests/images/raw_test.CR2`). The colour harness's frame and the pool export
pass no token. **Progress**: each band of `bands::run` is one step of the
token's progress (planned before the first band); a learned demosaic counts
its model windows instead (`Learned::plan_rows`, the band passes around it
quiet), so its progress ends at its report's `tiles`.

**Orientation.** LibRaw's `flip` mapped to EXIF by LibRaw's own
`"12435867"[flip]` (`sensor::exif_orientation`); the pixels are turned
(`framing::orient`) in every mode, and the frame's EXIF carries no Orientation.
`probe` says so as for a HEIF (breaking): orientation 1, the upright
size, the camera's value in `exif_orientation`. Every node that reads a RAW
sees that upright frame: `ImageAnalysis` (all its kinds) answers on a portrait
RAW exactly what it answers on the PNG `convert` wrote of it
(`tests/raw_orientation.rs`, `tests/segment.rs`).

**Fuzzed** (`fuzz/`, by hand): `raw_probe` and `raw_develop` under
AddressSanitizer, LibRaw and the shim compiled by clang with ASan and
libFuzzer's coverage (item 58; `PIXL_LIBRAW_CXX`/`PIXL_LIBRAW_CXXFLAGS`); seeds are every fetched RAW's first MiB. No
crash so far; the RAW test suites under ASan with leak detection, clean.

**The frame's EXIF** (`src/raw/exif.rs`; the shim holds at most 64 MiB of
values per handle, later entries skipped): the shim's EXIF callback keeps every
entry LibRaw's parser walks past (IFD0 or any IFD, the Exif IFD, GPS; Kodak's,
Interop's, SR2's, CR3's CMT3 makernote and CTMD's dropped in C++), with its
bytes as stored; the first of a tag wins. The blob is the photographic IFD0 tags
(the camera's own Make and Model), the Exif IFD **without the MakerNote** (item
49) and GPS, through `exif::blob_from_fields`; no Orientation; ExifVersion added
when absent; LibRaw's parsed numbers when the file has no Exif IFD (a CRW).

**Probe** (`raw::probe`, no photosite decoded): `raw_width × raw_height` turned
upright, orientation 1 with `flip`'s EXIF value in `exif_orientation`, channels
1, `raw_bps`, `as_shot_white`, the lens (the Exif IFD's, LibRaw's parsed values
where it has none; `focal_35mm` only from 0xA405), `camera_colour`. `sniff`
knows RW2, ORF, CRW, MRW, IIQ and X3F by their signatures as `"raw"`, never
sending an unknown file to LibRaw. A TIFF-rooted file whose IFD0 is an ordinary
full-size image (no DNGVersion, SubIFDs or CFA, not a CR2) is probed as a TIFF
first (`exif::looks_like_plain_tiff`); a DNG is always probed as a RAW.

**The previews, probed.** `SourceInfo::raw_previews` lists a
RAW's embedded previews in the order `EmbeddedPreview` tries them (LibRaw's
listing by area, then length; a DNG's NewSubfileType-1 directories by area),
without decoding a pixel: `format` (`Jpeg`, `Bitmap`, `JpegXl`, `Other`), the
upright `width × height` and the `orientation` it is turned by, its stored
`bytes`, `decodable` and `reducible`. `decodable` is `EmbeddedPreview`'s own
acceptance before it decodes: a camera format's JPEG whose header parses, a
camera's bitmap LibRaw unpacks as 8-bit grey or RGB with all its bytes
(`bitmap_decodable`, shared), a DNG preview at 8 bits whose colour space is
described. `reducible` is `decode_reduce` reading it: a camera format's
decodable JPEG that is not lossless. A camera format's JPEG is sized by its own
header, read **in place** from the file's bytes at the offset and length
LibRaw lists (`PixlRawThumbInfo.offset`, LibRaw's `toffset`; nothing unpacked
or copied out; a preview not starting with SOI is copied once and given one,
as LibRaw does); what LibRaw lists can be 0 × 0 or another image's. A bitmap is
sized by the bitmap LibRaw unpacks (they are small); a DNG's preview by its
directory. The first `decodable` entry is the frame `EmbeddedPreview` makes,
unless its bytes fail to decode (then the next). A host sizes a preview
thumbnail's `Resize` from that entry, never from the sensor's `width`/`height`,
which describe the develop. Empty for every other format; `#[serde(default)]`,
so a stored `SourceInfo` without it reads back. Contract:
`tests/preview_probe.rs` (the first decodable preview's size equals the frame
`EmbeddedPreview` makes, on a CR2, an X-Trans RAF, a portrait CR2 and NEF, two
ARWs and a DNG; a DNG's two previews stated; a DNG with none lists none and is
refused) and `src/raw/mod.rs`'s `preview_tests` (the in-place header equals the
unpacked preview's; `decode_reduce: None` is the preview as before, byte for
byte; the bitmap rule).

`probe` still reads the whole file (`fs::read`) and opens it with LibRaw,
which parses the container and decodes no photosite. Where a thumbnail's time
goes on a folder of the host's RAWs is measured by hand
(`measure_probe_against_the_previews_convert`, ignored, `PIXL_PREVIEW_DIR`):
probe, the full-size preview's thumbnail and the 1/8 one, with each convert's
`decode_ms` and `resize_ms`. Not yet run on Playroom's CR2s (they are not on the build machine). A header-only read is not a prefix: LibRaw parses a container
whose directories and boxes can lie anywhere in the file, so reading less
would mean a file-backed LibRaw stream in the shim (item 57); that waits for
the measurement to show the read dominating.

**Threads.** LibRaw decodes on one thread (no OpenMP); every step after is on
the request's `threads`, bit-identical at any count. Handles are per call and
`LIBRAW_NOTHREADS` is not defined (item 46), so four decodes at once equal one
(`tests/libraw.rs`).
