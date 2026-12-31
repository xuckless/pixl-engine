# DNG: reader, opcode lists, OpcodeList3, writers

Moved word for word out of CLAUDE.md on 2026-10-05 (the index is [CLAUDE.md](../../CLAUDE.md)). Item numbers ("item 33") refer to [pitfalls.md](pitfalls.md).

## DNG (`src/dng/`)

PIXL reads and writes DNG itself (Pass 6b), written from Adobe's Digital
Negative specification 1.7.1.0 (September 2023): `container.rs` walks the TIFF
structure in place, `ljpeg.rs` is lossless JPEG both ways, `read.rs` the reader,
`write.rs` the writer and the linear sink.

**Reading** (`dng::read::Dng`; the decoder names itself "PIXL DNG reader (DNG
1.7.1)" in the RAW node's report):
- **The structure**: classic TIFF and BigTIFF, either byte order; every
  directory from IFD0's chain, each SubIFD (recursively) and the Exif IFD; an
  entry whose value lies past the end of the file is dropped alone, never its
  directory. At most 256 directories are tried in a file (`MAX_DIRECTORIES`);
  the walk stops there. A BackwardVersion above 1.7 is refused.
- **The raw image** is the one directory with NewSubfileType 0 and a CFA or
  LinearRaw photometric interpretation; two are `Unsupported "raw frames"`.
  Strips and tiles, decoded in batches on the caller's threads
  (thread-independent): 1, uncompressed (8 and 16-bit, 32-bit floats, any other
  depth to 16 packed MSB first, each row from a byte); 7, lossless JPEG
  (`ljpeg`, T.81 process 14: predictors 1–7, point transform, restarts, `SSSS =
  16`; any frame shape holding the tile's samples) or, 8-bit YCbCr or grey, a
  baseline JPEG; 8, deflate (integers with the horizontal predictor 2 and its
  X2/X4 34892/34893; floats of 16, 24 (`DNG_FP24ToFloat`) and 32 bits with the
  floating-point predictors 3, 34894, 34895); 34892, lossy JPEG (turbojpeg,
  JPEGTables spliced in); 52546, JPEG XL (`decode::jxl::decode_tile`, integers
  at the codestream's depth — item 52 — or 16-bit floats). Floats stay floats
  (`SampleData::F32`); nothing is requantised. A strip or tile holding fewer
  rows than the image needs from it is a `Decode` error. A codestream (JPEG,
  lossless JPEG, JPEG XL) stating more than four times the image's first tile
  or strip (at least 65 536 samples) is refused from its header
  (`CODESTREAM_OVERSIZE`).
- **Levels** (chapter 5, item 50): the LinearizationTable (past its end, the
  last entry); BlackLevel per BlackLevelRepeatDim and sample (SHORT, LONG or
  RATIONAL), BlackLevelDeltaH/V per active column/row; the scale is `1 /
  (WhiteLevel − the plane's largest black)`, the largest black found as the DNG
  SDK's `MaxBlackLevel` does.
- **The opcode lists**: OpcodeList1 and 2 run as the develop's `dng_opcodes`
  says ([below](#the-opcode-lists-on-the-mosaic-srcdngopcoders)); their value
  maps (MapTable 7, MapPolynomial 8) run under `Skip` too, because they say what
  the stored values mean (an Adobe lossy DNG renders magenta and flat without
  its `0.0625x + 0.9375x³`; item 51). OpcodeList3 is never run:
  `DngInfo::opcode_list3` states it with its parameters, `DngInfo::geometry`
  where the frame lies, and `dng_lens_correction` translates it into the
  caller's `LensCorrection`
  ([below](#opcodelist3-as-a-lenscorrection-srcdnglensrs)).
- **Geometry**: ActiveArea; the CFA and black patterns' origin is the
  ActiveArea's top-left corner (the spec; LibRaw agrees, `tests/dng.rs`), held
  in `Sensor` re-anchored at the stored image's (0, 0); DefaultCropOrigin is
  relative to the ActiveArea; planes in another order (CFAPlaneColor) are put
  back in order with the matrices' rows and the neutral.
  **RowInterleaveFactor and ColumnInterleaveFactor** (E46, 0.21.0): the stored
  image (every strip or tile placed) is read as that many fields each way, the
  DNG SDK's row-interleaved image (`read::field_order`: field `f` holds rows
  `f, f + n, f + 2n, …`, the fields one after another), and every sample moved
  back to its row and column before anything else reads it; any compression,
  any factor from 1 to the image's size (past it is a damaged file). PIXL's
  reading is the whole stored image's, as the SDK's `dng_row_interleaved_image`
  wraps it; no Adobe-written JPEG XL DNG has been read to confirm the same of
  DNG 1.7's files (`dng::read::tests`
  `interleaved_rows_and_columns_are_read_back_in_place` pins the reading
  from the definition; **open**: read an Adobe-written interleaved JPEG XL
  DNG before this layout is stated as settled). Moving the samples back
  (`read::deinterleave`) copies the stored image into a second buffer of
  the same size, so an interleaved file's raw frame briefly holds two
  copies (a 45 MP 16-bit mosaic: about 90 MB each); a factor of 1 copies
  nothing. Such files were refused as Unsupported before 0.21.0. Refused by name: staggered CFA layouts,
  SubTileBlockSize other than 1, signed or 32-bit integers, a
  LinearizationTable over floats; in the pixel modes, non-square photosites
  (DefaultScale).
- **Colour** (chapter 6): XYZ → camera = AnalogBalance × CameraCalibration ×
  ColorMatrix per illuminant, the calibration only when the signatures match
  (both absent counts as equal); ForwardMatrix 1–3 only where every kept colour
  matrix has one ([The camera's colour](raw.md#the-cameras-colour-srcrawprofilers)),
  baked by `profile::bake` (item 68); one, two or DNG 1.6's three illuminants,
  an illuminant of 255 taking its temperature from IlluminantData's
  chromaticity (a spectral IlluminantData leaves its matrix out); a lone matrix
  of unknown illuminant stands at 6500 K. The neutral is AsShotNeutral, or
  AsShotWhiteXY through the matrix at its temperature. The calibration is
  applied per matrix before the interpolation (identical to the spec's where
  the two calibrations are equal, as on every fixture).
- **The EXIF** of a developed frame: `exif::read` on the file, TIFF/EP IFD0 EXIF
  tags moved to the Exif IFD, through `raw::exif::developed`. **Orientation**:
  IFD0's, for every image in the file. **`SourceInfo::dng`** (`DngInfo`):
  version, compression, linear, floating point, BaselineExposure,
  ForwardMatrix present, the opcode IDs, OpcodeList3 and the geometry.

### The opcode lists on the mosaic (`src/dng/opcode.rs`)

Pass 60 (DNG 1.7.1 chapter 7).
`RawMode::Develop` and `Scene` take `dng_opcodes: DngOpcodes { list1, list2:
OpcodeUse::{Apply, Skip} }`, required (a break; Playroom applies both). A camera
format ignores it. The maths of each opcode is on `OpcodeUse::Apply`.
- **Where: in the reader, over the whole frame** (`Dng::sensor`, chosen over the banded develop: List1 must run before the
  LinearizationTable). OpcodeList1 runs on the stored values in place;
  OpcodeList2 on the frame normalised to linear reference values (black 0,
  white 1, `f32`) over the active area — so a DNG with List2 opcodes holds a
  transient `f32` copy of the mosaic (~+400 MB at 100 MP). Develop and Scene see
  the same corrected frame.
- **Decided before a sample moves** (`opcode::plan`, both lists; item 74):
  under `Skip` every opcode but the value maps is skipped and reported; an
  opcode stating a DNG version past 1.7.1, one PIXL does not run on the mosaic
  (the warps, FixVignetteRadial, anything unknown) or a bad-pixel opcode on a
  frame that is not Bayer (FixBadPixelsConstant also on floats or in List2) is
  refused by `raw.dng_opcodes.list1` / `list2` naming it, unless the file marks
  it optional (then skipped, the line says why); unreadable parameters are a
  `Decode` error naming the opcode (skipped when optional); "preview may skip"
  is reported and ignored.
- **What runs:** FixBadPixelsConstant (4), FixBadPixelsList (5), TrimBounds
  (6), the value maps (7, 8), GainMap (9), Delta and ScalePerRow/Column (10–13),
  each over its area, planes and pitch, in its list's image (the stored image
  for List1, the active area for List2). A TrimBounds narrows what later
  opcodes see, and the frame is cut to it after the list (`read::trim`).
- **The clip:** OpcodeList1 rounds integers once into `0..=65535` and holds
  floats to `0..=1`. **OpcodeList2 clips at 1 only and keeps negatives**,
  so Scene's shadows keep their read noise below black (the
  spec's levels chapter recommends that, against its own opcode rule). A value
  map clips both ways. The top clip loses real corner highlights (a raw 0.5
  under a gain of 4.7), as the DNG SDK does: noted, to revisit if Scene into
  headroom ever wants them.
- **Units, as the DNG SDK reads them:** a delta is in code values in List1, in
  1/65 535 of the range in an integer DNG's List2, as stored in a float DNG's.
  A GainMap point is placed by the image's height and width, interpolated
  bilinearly with edge points carried past the map; a plane past the map's
  planes takes its last.
- **The bad pixels:** FixBadPixelsConstant takes the DNG SDK's rounded mean of
  a photosite's same-colour neighbours not holding the constant (outside the
  image left out). `BayerPhase` is read as the spec states it (0 = red at
  top-left); **the DNG SDK's `IsGreen` tests the opposite parity**, which would
  patch a red photosite from blue ones. FixBadPixelsList is PIXL's rule (the
  spec gives none): a point from the first ring of good same-colour neighbours;
  a rectangle interpolated across its narrower axis from the nearest good
  same-colour photosite each side, weighted by distance. Every value is read
  before the opcode. Rectangles covering more photosites, summed, than the
  image holds are refused; the work is linear in the image.
- **Reported:** the `RawDecode` node's `MosaicValue::opcodes`, one
  `DngOpcodeLine` per opcode of both lists (list, index, ID, name, flags, ran,
  what it did or why not, the area).
- **Measured:** `Skip` is the old reader byte for byte (14 renders of the nine
  fetched DNGs hashed against `dev` 421ef3b); `Apply` changes only the two with
  List1/2 corrections: the Pixel 6 Pro's four GainMaps take its sky's top
  corners from 0.36 of the top centre to 0.71–0.73 (the camera's own preview
  0.78–0.80), and the CHDK Canon's 9 591 photosites at 0 are patched, nothing
  else moving. A synthetic DNG holds the placement exactly; every opcode
  against its formula, the clips, the flags and 1 = 7 = 16 threads
  (`dng::opcode::tests`). The writer carries the lists verbatim.
- CLI `--dng-opcodes <apply|skip>,<apply|skip>`; `probe` prints List3.

### OpcodeList3 as a LensCorrection (`src/dng/lens.rs`)

Pass 61. `dng_lens_correction(source: SourceInfo, raw: RawMode) ->
DngLensSuggestion { lens: Option<LensCorrection>, lines: Vec<DngOpcodeLine> }`,
pure and advisory: it reads what `probe` returned and nothing else, and PIXL
never runs OpcodeList3 on its own. `raw` is the develop the picture will have
(its crop, resolution and opcode lists decide where the frame lies); `outside`
and `resampler` come back `None` for the caller to name (Playroom: `Crop` when a
DNG opens).
- **The frame.** `DngInfo::geometry` (`DngGeometry`, from the tags without
  decoding: stored size, ActiveArea, the default crop as the develop keeps it,
  the half-size cell, each plane's colour, IFD0's Orientation) and the
  develop's own area code (`raw_scene::areas_in`, `cell_areas_in`,
  `bands::cell_grid_of`).
- **The translation, exactly** (maths on the module): the opcodes act on the
  demosaiced active area, centre `ĉ (W − 1)`, `r = 1` the farthest pixel's
  distance `m`; the centre is carried to the frame's coordinates (over the cell,
  turned with the frame) and the unit is `RadiusUnit::Focal { x = y = m / the
  frame's longer side }`. WarpRectilinear → `Rectilinear`, or
  `RectilinearPlanes` when the sets differ (tangential terms turned with the
  frame); WarpFisheye → `WarpFisheye` / `WarpFisheyePlanes`; FixVignetteRadial
  → `Vignetting { apply: Multiply }`, `at: Source` before the list's warp and
  `Corrected` after; WarpRectilinear2 → `Rectilinear` when its terms are
  WarpRectilinear's (even `r⁰ … r⁶`, the valid radius covering the frame, not
  reciprocal), the spec's skip rule kept. An identity (a warp of `kr0 = 1`
  alone, zero vignetting, a GainMap of ones) is reported, not carried.
- **What it cannot carry** (a second warp or vignetting, a GainMap, higher or
  odd terms, a later DNG version) is refused when the file requires it, every
  one named (`Unsupported "dng lens correction"`), and left out with its line
  saying why when optional. A host that accepts a loss can remove the opcode
  from `source.dng.opcode_list3` itself: the engine never drops one. Refused:
  a source that is not a DNG (`source`), an embedded preview (`raw`), a frame a
  TrimBounds of OpcodeList1/2 cuts under `Apply` (`Unsupported`), an optical
  centre outside the developed frame.
- **Measured** (`tests/dng.rs`): three WarpRectilinear planes with tangential
  terms off-centre, under every crop and four orientations, within 0.0014 px of
  the spec's formula (bound 0.05); half size within 0.0015; FixVignetteRadial
  within 1.5e-5 of the spec's gain; the Pixel 6 Pro's warp translated and run,
  the Sigma fp's identities reported.
- CLI `pixl dng-lens <in.dng> [--raw develop|scene] [--raw-half]`, and `convert
  --lens-dng` (with `--lens-outside`, `--resampler`); Node
  `dngLensCorrection(source, raw)`.

**Writing `Encode::Dng`** (`dng::write`, on the `tiff` crate's encoder), from
LibRaw's frame (any camera format, `index` naming the frame of a multi-frame
file) or the reader's (a DNG):
- 256 × 256 tiles, uncompressed or lossless JPEG with the caller's predictor
  (two components for a two-wide CFA, one per sample otherwise); a float frame
  uncompressed only (`encode.compression`).
- **`DngCompression::JxlLossless { effort, interleave }`** (E46, 0.21.0):
  Compression 52546, each tile one lossless modular JPEG XL codestream (16 bits
  per sample, one channel, or three for a LinearRaw frame; libjxl's `effort`
  1–9, `encode.compression.effort`; encoded on one thread each, the tiles on
  the caller's threads, so the bytes do not depend on the count). `interleave`
  is written as RowInterleaveFactor = ColumnInterleaveFactor: 1 stores the
  mosaic as it lies; past 1 it must be the CFA's repeat, square (2 for Bayer,
  6 for X-Trans; `encode.compression.interleave`, which also refuses it on a
  LinearRaw or monochrome frame), and every colour plane is stored together
  (the read's `field_order`, the edge tiles padded as stored). A float frame,
  or one of 2 or 4 samples, is refused by `encode.compression`. The file states
  DNGVersion and DNGBackwardVersion 1.7, so an older reader refuses it rather
  than misreading it; **LibRaw does not read it** (PIXL's own reader does, item
  48: PIXL reads every DNG itself); the test accepts LibRaw refusing or reading
  it exactly. `DngWritten::compression` is `"JPEG XL lossless, effort N,
  interleaved 2 × 2"` or `", not interleaved"`. CLI `--encode dng --jxl-tiles
  [--effort N] [--interleave N]` (`--interleave` 1 unless stated: the
  interleaved layout is the reader's guess above, unverified against
  Adobe's files, so 1 is the one layout stated as safe for other readers).
  `Encode::Dng.predictor` is unused here and still held to 1–7, as under
  `Uncompressed`. `DngCrop::None` stores the whole
  sensor and states ActiveArea; `ActiveArea`/`Best` store the active area,
  `Best` with the DefaultCrop.
- Levels: BlackLevel per position and sample anchored at the active area's
  corner, folded to its smallest period, refused above the DNG SDK's 8 × 8
  (`encode`); the deltas where the source has them; WhiteLevel per sample = the
  largest black + the smallest range over the pattern (a clipped colour never
  reads as unclipped). `apply_scaling` writes `(v − black)/(white − black)` to
  0–65535, clipped (`loss.quantisations` 1).
- Colour: the matrices as ColorMatrix1–3 with CalibrationIlluminants, as exact
  rationals; AsShotNeutral as exact ratios of the camera's multipliers. A camera
  with no matrix is refused by `encode` (ColorMatrix1 is mandatory but for
  monochrome).
- Identity: DNGVersion 1.4 (1.6 with a third matrix, 1.7 with JPEG XL tiles), UniqueCameraModel, the
  camera's Make, Model and photographic IFD0 tags, Orientation, the Exif and GPS
  IFDs without the MakerNote, Software `PIXL x.y.z`; the MakerNote as
  DNGPrivateData in Adobe's "MakN" form with its original byte order and offset,
  MakerNoteSafety 0 (a CR3's MakerNote does not travel, and
  `DngWritten::notes` says so). OriginalRawFileName when the source was a path.
- `embed_original`: OriginalRawFileData as the spec lays it out (big-endian
  fork, 64 KiB zlib blocks), OriginalRawFileDigest = MD5 of that data (item 54).
- `preview`: PIXL's Develop as a 1024-pixel sRGB JPEG in a SubIFD;
  `thumbnail`: 256-pixel RGB in IFD0; both unturned. Without a thumbnail the raw
  image is IFD0.
- **DNG → DNG** re-encodes from the reader's frame, the value maps not run, the
  LinearizationTable applied and not written; the colour and profile tags
  (`write::PROFILE_TAGS`), DNGPrivateData and (when asked) the embedded original
  copied verbatim (`encode.embed_original` refuses a DNG with none). The opcode
  lists (and masked areas, user crop, gain table map) travel only when the
  stored area and scaling are unchanged — refused by `encode.crop` /
  `encode.apply_scaling` otherwise; a DNG whose OpcodeList1 acts before its
  LinearizationTable is `Unsupported "dng from dng"`. CFAPlaneColor is written
  in the source's order, which its per-plane tags follow; a NoiseProfile held
  in IFD0 travels with the raw image's tags.
- `TranscodeReport::dng` (`DngWritten`, returned by `transcode`):
  compression, stored size, white levels, black pattern size, matrices,
  previews, the original, the MakerNote, opcode lists carried, notes on what
  was left out.

**`Encode::LinearDng { compression }`** (`write::linear`): the rendered frame,
every edit baked in, as LinearRaw for another raw editor. Three channels,
`Depth::Sixteen` or `F32`; the conversion's own output description must be
linear light in CICP primaries 1, 9 or 12 (transfer 8) or PIXL's linear PixlRGB
profile (`LinearPixlRgb`), refused by `color` otherwise — at `validate` for a
named target, at the encode for `Preserve`. ColorMatrix1 = XYZ → those primaries
(D65), CalibrationIlluminant1 21, AsShotNeutral 1, 1, 1, no profile or curve; a
float frame with `m = max > 1` stored ÷ `2^⌈log₂ m⌉` (exact) with that as
BaselineExposure; Uncompressed (16 or float), `Lossless { predictor }` (16-bit),
`Deflate` (floats). EXIF and XMP under the policy; UniqueCameraModel "PIXL
render of <make> <model>"; no ICC or CICP.

**Measured**: PIXL's reader against LibRaw on the five fetched DNGs LibRaw
reads, and PIXL's DNGs of the CR2 and RAF — every active-area sample equal,
matrices and neutrals equal to LibRaw's single precision
(`dng::read::tests::the_reader_agrees_with_libraw`), and as fast or faster (the
ProRAW 118 ms against 405); the lossy DNGs LibRaw cannot read develop. The CR2 →
DNG, whole sensor: 28.27 MB in 0.31 s, the embedded original back byte for byte.
The mosaic back bit for bit through PIXL's reader and LibRaw at every predictor
was measured before the graph port and is **not pinned by a test now**. The X-E1 RAF's DNG: Scene of
the DNG = Scene of the RAF within 1e-5. `LinearDng`: a Scene frame read back × `2^k`
is the frame bit for bit. JPEG XL tiles (E46): the CR2's and the RAF's mosaic
back bit for bit through PIXL's reader at interleave 1 and the CFA's repeat,
bytes identical at 1 and 5 threads (`tests/dng.rs`); the size and encode/decode
time against lossless JPEG on the 25.5 MP CR2 and a 45 MP RAW is the by-hand
`jpeg_xl_tiles_against_lossless_jpeg_timing` (`PIXL_DNG_JXL_RAWS`), **not yet
run; E46 stays open until its figures are here** (Playroom measured whole-plane JPEG XL about 10% under LJ92 on three
CR2s). **Removed:** rawler's DNG writer (Passes 2–5); its
0.7.2 hashes the uncompressed file for OriginalRawFileDigest, so its check
refuses PIXL's (and the DNG SDK's) spec-conforming digest.
