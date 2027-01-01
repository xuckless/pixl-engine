# Formats, encoders and metadata

Moved word for word out of CLAUDE.md on 2026-10-05 (the index is [CLAUDE.md](../../CLAUDE.md)). Item numbers ("item 33") refer to [pitfalls.md](pitfalls.md).

## Format matrix

Every pixel format converts to every other. RAW converts to all of them and to
DNG. **Nothing outputs RAW**; a raw DNG is written from RAW only, and a linear
DNG (`Encode::LinearDng`) from any rendered frame in linear light.

| Source | Decoder | Notes |
|---|---|---|
| JPEG | `turbojpeg` (libjpeg-turbo, SIMD) | greyscale stays 1 channel, everything else RGB |
| PNG | `png` 0.18 | palette, sub-byte grey and tRNS expanded, 8/16-bit kept (`probe` states the decoded channels); reads `cICP`; `eXIf`/`iTXt` before or after the image; an animated PNG is refused |
| HEIF/HEIC/AVIF | `libheif-rs`, with the `libheif` feature ([below](#libheif-is-a-feature)); a 4:2:0/4:2:2 picture's colour made by PIXL from libheif's coded planes ([below](#heifs-subsampled-colour-srcdecodeheif_ycbcrrs)) | 8/10/12-bit, RGB/RGBA, reads the `nclx` colour box. **On iOS and iPadOS, Apple's ImageIO** ([below](#heif-on-ios-and-ipados-srcdecodeheif_image_iors)) |
| JPEG XL | in-house wrapper over libjxl (PIXL's own bindings, `src/jxl_sys.rs`) | 8/16-bit integer and 32-bit float, 1–4 channels; its colour as CICP or the ICC profile the file holds ([CICP](colour.md#colour)); `Exif`/`xml ` boxes; integers above 16 bits refused; a codestream orientation is applied by libjxl, so `orientation` is 1 and the Exif tag stays in `exif_orientation`, as HEIF's; decoded on the request's threads |
| Master cache | the JPEG XL reader, then the `pixl` box ([The master cache](master.md#the-master-cache-srcmaster_cachers)) | `convert` only: a render resumed at the seam |
| TIFF | `tiff` 0.11 | 8/16-bit integer and 32-bit float (`Depth::F32`) grey/greyA/RGB/RGBA; EXIF lifted out of the directory; a multipage file composites its pages (below) |
| PSD | PIXL's own reader (`src/decode/psd.rs`) | 8BPS versions 1 (PSD) and 2 (PSB), 8-bit RGB/grey only; layers composited (below), else the merged image; the `ICCP` resource (1039) is the ICC |
| GIF | PIXL's own reader (`src/decode/gif.rs`) | GIF87a/89a, 8-bit; an animated GIF decodes as its final composited frame (below); no ICC in GIF, so the meta is default |
| WebP | `libwebp` | 8-bit; animations refused rather than silently reduced to a frame |
| RAW (CR2/CR3/ARW/NEF/RAF/RW2/ORF…) | LibRaw 0.22.2 with PIXL's shim, compiled into the library (`libraw-src`) | mosaic, or developed via [`RawMode`](raw.md#raw-to-pixels) |
| DNG | PIXL's own reader (`src/dng/read.rs`, DNG 1.7.1) | every compression DNG defines: uncompressed and packed, lossless JPEG, deflate (integers and 16/24/32-bit floats), lossy JPEG, JPEG XL; see [DNG](dng.md#dng-srcdng) |

| Sink | Encoder | Accepts |
|---|---|---|
| `JxlLossy` / `JxlLossless` | in-house wrapper over libjxl (`src/jxl_sys.rs`) | 1–4 channels, 8 or 16-bit; `JxlLossless` 32-bit float too (IEEE single, read back bit for bit). `JxlLossless` writes grey 8-bit and RGBA 16-bit as `pixel` states them, read back through `Pixels` bit for bit, alpha straight (`lossless_jxl_holds_grey_8_and_rgba_16_and_pixels_reads_them_back_exactly`, Playroom's E47) |
| `MasterCache` | the JXL writer, lossless float, with a `pixl` box | `colour: Master`, the fields before the seam only ([The master cache](master.md#the-master-cache-srcmaster_cachers)) |
| `JxlJpegRepack` | libjxl JPEG reconstruction | JPEG source only, no resize, no pixel work |
| `JpegFromJxl` | libjxl JPEG reconstruction | JXL source that carries reconstruction data |
| `Jpeg` | libjpeg-turbo | 8-bit, 1 or 3 channels |
| `Png` | `png` 0.18 | 8 or 16-bit, 1–4 channels |
| `Avif` | libheif + aom (the `libheif` feature); `EncoderUnavailable` without it, before anything is rendered | 8/10/12-bit, 3 or 4 channels |
| `Tiff` | the `tiff` crate's directory encoder + `weezl`/`flate2` | 8 or 16-bit, or 32-bit float (SampleFormat 3), 1–4 channels, EXIF as a real sub-IFD |
| `WebP` | libwebp | 8-bit, 3 or 4 channels, ≤ 16383 px per side |
| `Dng` | PIXL's own writer (`src/dng/write.rs`) | RAW source only |
| `LinearDng` | PIXL's own writer | 3 channels, 16-bit or 32-bit float, a linear output description with known primaries |
| `Pixels { sample }` | none: raw samples, little-endian, rows packed | `Sink::Bytes` only, 1–4 channels, `U8`/`U16`/`F16`/`F32` matching the depth; the colour description is the sink's stated signal (`EncodeFile`'s `SdrSignal`/`Hdr`/`Linear`), and the write is reported by the `EncodeFile` node's detail |

HEIC is read through libde265 and never written, so no GPL x265 ships.

A buffer the encoder cannot take is `Unsupported`, naming the `pixel` field that
would fix it. PIXL will not drop your alpha channel or halve your bit depth to
make a request succeed.

**PSD reading** (`src/decode/psd.rs`, semantics adapted from
storytold/craft-psd). A layered file as a graph is `graph_from_psd`
(`Still` → `Place` → `Composite`, masks as `MaskRaster`, isolated groups as
`Subgraph`s; [graph.md](graph.md#layered-files-lowerlayered_filesrs)). This
decoder path composites a layered file (layer-info present and non-empty)
decodes to RGBA8 (grey+alpha8 for a greyscale file, so its profile still
describes it) by compositing the layer tree bottom-to-top onto a transparent
canvas with the W3C
source-over-with-blend formula in sRGB `0..=1` space: each layer's alpha
(layer alpha × opacity × user mask) times its blend mode, Dissolve
selecting per pixel by `dissolve_fraction`. Hidden layers (flags bit 1)
are skipped, a hidden folder with all it holds. A group is its bounding
divider (lsct type 3) and its folder record (type 1/2), whose blend, opacity
and mask composite the group's own canvas below; a folder whose blend is
`pass` is Pass Through (no canvas; with opacity or a mask, the premultiplied
mix of the backdrop and the result). Clipped layers are drawn on their base
made opaque, which then takes its alpha back. An adjustment or unread fill
layer is refused (`psd adjustment layer`: `graph_from_psd` applies the
adjustments). Groups nest 16 deep at most (`data`). `max_pixels` holds each
layer and mask rectangle, and the canvases alive at once together.
User masks (channel −3, else −2) scale alpha inside the mask rectangle
and take the mask record's default colour outside it. With no layers the
merged image decodes as stored, its first extra channel taken as alpha
only under craft-psd's merged-transparency rules (a negative layer count,
a `Mtrn` global marker, or the alpha-name rule). Compression 0/1/2/3
(raw, PackBits RLE with u16 row counts, zlib, zlib with 8-bit prediction)
all decode. Version 2 (PSB) reads with the widened lengths craft-psd's
`len_field` names: the layer/mask section length, the layer-info length,
layer channel lengths and the tagged-block lengths of its thirteen
spec keys (eight more observed in the wild) are u64, and the RLE row
counts are u32; the colour-mode, image-resources, layer-extra, mask and
blending-ranges lengths stay u32 in both versions. Refused by `Decode`
naming the value: any other version, depth other than 8, colour modes
other than RGB/grayscale, compression other than 0–3, an unknown blend
key. Mask parameters (density/feather), blending ranges ("Blend If"), vector
masks, fill opacity and layer effects are not applied (`graph_from_psd` notes
each); the merged image's white matte is not removed.

**GIF reading** (`src/decode/gif.rs`; as a graph, `graph_from_gif` puts one
`Still` per frame under a `Sequence` — [graph.md](graph.md#layered-files-lowerlayered_filesrs)).
A still-image decode: every frame
is drawn onto a logical-screen canvas honouring its Graphic Control
Extension — pixels at the transparent colour index are not drawn, and
the disposal method is applied before the next frame (0/1 leave the
canvas, 2 restores the frame's rectangle to transparent, 3 restores the
canvas to its state before that frame) — and the **final composited
frame** is the output (a one-frame GIF is that frame; the last frame's
own disposal has no next frame and is not applied). Interlaced rows are
de-interlaced; local colour tables win over the global one. Output is
RGBA when the final frame's GCE declares a transparent index, else RGB.
Delay times are ignored. PIXL writes no GIF: `suggest_encode` refuses a
GIF naming `Encode::Png`, as a PSD's names `Encode::Tiff`.

**Layered TIFF** (`src/decode/tiff.rs`, `composite_pages`; as a graph,
`graph_from_tiff` lowers its pages as Normal `Composite`s —
[graph.md](graph.md#layered-files-lowerlayered_filesrs)). A TIFF with more
than one page (Photoshop writes its layers as pages) decodes, under
`InputFormat::Tiff`, by compositing **all pages in file order as
successive layers, first page at the bottom**, each aligned at the
top-left of a canvas sized to the largest page, with straight
source-over and each page's own alpha (pages without alpha are opaque; the
output is grey+alpha when every page is grey, else RGBA with grey
replicated, at the pages' common depth; differing depths refuse by name).
Reduced-resolution directories (`NewSubfileType` bit 0) are not layers and
are skipped; a transparency-mask directory (bit 2) is refused. The pages,
their metadata and the canvas count together against `max_pixels`. TIFF layer metadata (blend modes)
is not applied in this v1. A one-page file is untouched, byte for byte.
A `RasterRef::Tiff` raster is different: it stays single-page and a
multipage file refuses by the raster's field — which page a mask
raster is is not PIXL's to pick.

**Bounds on untrusted files.** An XMP packet inflates to at most 64 MiB (a
JXL's metadata boxes hold at most that), a JPEG carries at most 500 scans,
and a DNG's JPEG XL tile is no larger than its tile. Each is refused by name,
whatever `Limits` states. A TIFF's planes (`PlanarConfiguration` 2) are
interleaved on reading, and one strip may be as large as the file.

### libheif is a feature

`libheif` is an off-by-default Cargo feature, and it is in no binary PIXL
ships. Without it:

- iPhone and iPad read HEIC and AVIF through Apple's ImageIO
  ([below](#heif-on-ios-and-ipados-srcdecodeheif_image_iors)).
- Everywhere else the host decodes HEIC and AVIF with the system's decoder and
  passes the pixels; PIXL refuses the file as `Unsupported` ("HEIF pixels").
- `probe` still reads a HEIF's header.
- Writing AVIF is `EncoderUnavailable`.
- A HEIF gain map by its item needs the feature.

With the feature, everything this page says of libheif holds.

### HEIF's subsampled colour (`src/decode/heif_ycbcr.rs`)

libheif turns 4:2:0 and 4:2:2
into RGB with nearest-neighbour chroma by default, and its bilinear option
indexes the chroma at `cx / 2` in its border loops (up to 154 codes on the
iPhone corpus); Core Image upsamples bilinearly from centre-sited chroma, edge
repeated. So PIXL asks libheif for the coded planes and makes the colour
itself:
- **The planes**: libheif's C API (`libheif-sys`, sharing `heif_sys`'s
  `Library` and `check`), `ignore_transformations`, strict, and an output
  `nclx` with matrix and primaries unspecified and the range the image's own
  `nclx` will carry, so libheif's conversion pipeline is empty (without it
  libheif re-converts any non-sRGB `nclx`, an iPhone's P3, through RGB and
  back; libheif-rs has no setter, hence the C API). The range is settled as
  libheif settles it: the primary's `colr nclx` unless 2/2/2 full, else a
  grid's first tile's, else the HEVC SPS's `video_full_range_flag` (0 without
  a VUI) (item 65).
- **The siting** (`HeifInfo::chroma_siting` in `probe`): what the stream
  states (HEVC VUI `chroma_sample_loc_type_top_field` for 4:2:0, types 0–5;
  AV1 `av1C` `chroma_sample_position`, vertical = `Left`, colocated =
  `TopLeft`), else **the centre** (`ChromaSiting::Assumed(Centre)`).
  On macOS 27.0 centre is ≤ 1.27 codes from Core Image on
  every iPhone file; H.265's default `Left` 13–28.
- **The conversion**: chroma sample `j` at luma position `2j + offset` per
  halved axis, lerped by distance, edge repeated; then libheif's own
  arithmetic in `f32` (Kr/Kb by its table, unknown codes its BT.601
  constants; its limited-range factors `1.1689`, `1.1429`; `(int)(v + 0.5)`
  clipped; rounded once at the coded depth). Rows in runs on the request's
  `threads` (`decode_capped` takes them; `decode::decode` is 1), bit-identical
  at any count (`the_rows_are_the_per_pixel_conversion_at_any_thread_count`).
- **The transformations** in the primary's association order with libheif's
  rounding: `irot` (counter-clockwise quarters), `imir`, `clap` (left toward
  zero, other edges to nearest, clamped); alpha goes through them too.
- **Held to libheif** with nearest sampling (`cfg(test)`,
  `the_arithmetic_is_libheifs_but_for_the_sampling`): within 1 code at 8 bits;
  exact at 10 and 12, full and limited range, on PIXL's own AVIFs
  (`high_depth_is_libheifs_exactly_in_either_range`).
- **The cap** (`limits`) holds the stored size (`ispe`) as well as the size
  after `clap`: the decoder makes the whole picture first.
- **Left to libheif**: 4:4:4 and monochrome, codecs other than HEVC and AV1,
  an AV1 item no `colr` gives a range, a grid or `iden` whose sources carry
  their own `irot`/`imir`/`clap`, matrices 0/8/16, planes of different
  depths.
- **Reported**: `HeifInfo::chroma_siting` in `probe` (only the decode sets
  `Meta::chroma_siting`). Cost: 48 MP, 6 threads, 80 ms of
  conversion over libheif's 310 ms HEVC decode (libheif's own RGB decode
  474 ms).
- **Found, not changed**: libheif's limited-range factors are 256/219 and
  256/224 at every depth, where the exact rescale is 255/219 and 255/224 at 8
  bits (1023/876 at 10). PIXL keeps libheif's; no iPhone file is limited range.

### HEIF on iOS and iPadOS (`src/decode/heif_image_io.rs`)

Without the `libheif` feature, iOS and iPadOS decode HEIC and AVIF with ImageIO and link neither libheif nor libde265. The
`DecodeFile` node's line in the report names which one ran. Written against Apple's documented calls; **nothing has run on an iPhone or iPad yet**.

- **The samples are the image's stored ones**, copied out of the `CGImage`'s data
  provider: nothing is drawn, so nothing is converted. A layout that shows a
  change (premultiplied alpha, floats, an extended range) is refused by
  `cg_pixels.rs`. 8 bits stay 8; ten or sixteen become `Sixteen` over the full
  range.
- **PIXL reads everything else from the container**, with the walk every
  platform shares: the size (held to `limits` before ImageIO gets the file), the
  coded depth, ICC, `nclx`, light levels, Exif, XMP and IPTC.
- **Turns and cuts** (`irot`, `imir`, `clap`) are PIXL's (`heif_transform.rs`),
  so the frame is the one other platforms give. A picture that ImageIO hands over
  at another size than the file stores is refused.
- **Refused by name:** writing AVIF; applying a HEIF's gain map
  (`GainMapMode::Apply`: ImageIO gives no image by its item; the map is still
  found and described, and `Base` works); a primary image that is neither HEVC
  nor AV1.
- **Not to be had:** the coded Y'CbCr planes. Apple upsamples the chroma its own
  way, so no sample is claimed equal to libheif's and `Meta::chroma_siting` is not
  set. ImageIO has no strict mode: PIXL refuses an image it does not call
  complete. It takes no thread count and cannot be cancelled inside a decode, as
  no codec here can.
- **To check on a device:** that the samples are in the file's own colour space
  for a P3, a PQ and an HLG file, and that a turned iPhone photo comes unturned.
  Apple's documents say so of `CGImageSourceCreateImageAtIndex` in general, not
  of each file.

Apple's AVIF encoder is not used; changing that needs its own decision.

### A reduced JPEG decode (`decode_reduce`)

`ConvertRequest::decode_reduce: Option<DecodeReduce>` (`Half`, `Quarter`,
`Eighth`) decodes a JPEG through libjpeg-turbo's scaled inverse DCT
(`decode::jpeg::decode_jpeg_reduced`): each 8 × 8 block reconstructed at 4 × 4,
2 × 2 or 1 × 1 (an eighth is the block's DC term, its mean), the frame
`ceil(w / d) × ceil(h / d)`. It is the decode, not a resample: everything after
treats the reduced frame as the source (`frame_width`/`frame_height` say it;
normalised framing, lens and retouch geometry hold; a region is the reduced
render, cut), and a `Resize` after it starts there. `limits` hold the frame
decoded. One libjpeg-turbo call, single-threaded: the same bytes at any
`threads`. `None` is the full decode, byte for byte.

Honoured for `InputFormat::Jpeg` and a camera format's JPEG preview
(`RawMode::EmbeddedPreview`, [raw.md](raw.md)). Refused by `decode_reduce`:
every other input or raw mode (validate), `JxlJpegRepack`, `JpegFromJxl` and
`Dng` (no decode), `MasterCache` (the cache holds the full-size master),
`enhance[0]: JpegReconstruct` (it reads the coefficients at full size); at the
decode, a lossless (SOF3) JPEG, a bitmap preview and a DNG's preview; and
`gain_map: Apply` (validate: the map is stored against the full-size base; a
reduced UltraHDR JPEG reads its base, `GainMapMode::Base`). Carried EXIF is the
source's, as after any resize: PIXL never rewrites `PixelXDimension` /
`PixelYDimension`, so they state the full-size frame. Contract: `src/decode/jpeg.rs`'s tests (sizes on odd sides, grey and
4:2:0; `None` equal to the full decode; an eighth within 2 of each block's
mean; lossless refused; the cap on the reduced frame) and
`tests/preview_probe.rs` (a lossless JPEG and `Apply` refused by the field,
limits on a reduced preview).

### Bit-exact paths

Only two conversions reproduce their source byte-for-byte, and they are inverses:
`JxlJpegRepack` (JPEG → JXL) and `JpegFromJxl` (JXL → JPEG). The second works
**only** when the JXL carries JPEG reconstruction data; otherwise it returns
`Unsupported` rather than quietly re-encoding, which would be lossy.

Everywhere else, "lossless" means lossless *of the decoded pixels*. A JPEG → PNG
keeps every decoded sample but can never reproduce the JPEG bitstream.

---

## Encoder parameters

**Quality and effort are different axes.** Quality (or distance) decides how much
detail survives; effort and speed decide only how long the encoder works to reach
the same quality. *"Best detail" is distance 0 / quality 100 / lossless — never
effort 1.*

| Codec | Quality axis | Effort / speed axis | Notes |
|---|---|---|---|
| JXL | `distance` 0.0–25.0 (0 = mathematically lossless, ~1.0 visually lossless) | `effort` 1–9 | effort buys density for time, not quality |
| JPEG | `quality` 1–100 | `optimize` (Huffman) | 8-bit, 1 or 3 channels |
| PNG | lossless always | `compression` Fast/Balanced/Best | |
| AVIF | `quality` 1–100 under a `tune` (`Psnr`/`Ssim`/`Iq`), or `lossless` | `speed` 0–9 (0 = slowest, smallest); `threads` 1–64 | `bit_depth` 8/10/12, `chroma` 420/422/444, `matrix` 601/709/2020/identity, `tiling` Single / Grid { tile } — see [AVIF](#avif-srcencodeheifrs) |
| WebP | `quality` 1–100, or `lossless` | `method` 0–6 (6 = smallest) | 8-bit, ≤16383 px |
| TIFF | lossless always | `compression` None/LZW/Deflate | |
| DNG | lossless always | `predictor` 1–7 | RAW source only |
| Linear DNG | lossless always | `compression` Uncompressed / Lossless { predictor } / Deflate | the rendered frame |

Lossless AVIF requires `Chroma::Yuv444` — subsampling discards chroma, so the
combination is refused rather than silently producing something that is not
lossless. It is lossless *of the decoded pixels* only with `matrix:
YCbCrMatrix::Identity`: any other matrix rounds RGB → Y/Cb/Cr before the codec.

### AVIF (`src/encode/heif.rs`)

The one HEIF-family export (HEIC is read, never written), and only with the `libheif` feature. Every knob
the AV1 encoder has is the caller's, each required with no default, and each
refused by its field: `Encode::Avif { quality, lossless, bit_depth, chroma,
speed, matrix, gain_map, threads, tune, tiling }`.

- **`speed` 0–9** (libheif's aom plug-in refuses 10; `encode.speed`).
- **`threads` (1–64, `encode.threads`)** is the AV1 encoder's own count.
  **From 2 threads up the file is byte-identical**
  (`the_thread_count_changes_no_byte_from_two_up`); **at 1 thread it is
  another file** of the same quality (libheif leaves aom's row multithreading
  off; `one_thread_is_another_encode_of_the_same_quality`; item 64). The
  engine's own stages stay bit-identical at any `ConvertRequest::threads`.
- **`tune: AvifTune::Psnr | Ssim | Iq`** (2026-10-02: all three,
  required; libheif chose `ssim` unasked). `Iq` is aom's still-image tuning
  (aom ≥ 3.12); an encoder without it, or a plug-in that is not aom (no
  `speed`, `threads` or `tune` parameter), is `EncoderUnavailable` naming
  `encode.tune` — PIXL never skips a stated parameter. `Iq` with `lossless` is
  refused by `encode.tune` (aom refuses its chroma delta quantisation
  beside lossless). The three put `quality` on different scales, so a host's
  presets are pairs of (tune, quality).
- **`tiling: AvifTiling::Single | Grid { tile }`** — one coded image, or a
  HEIF `grid` item over square `tile × tile` AV1 stills (an iPhone's own HEIC
  is 8 × 6 tiles of 512). Rules on the type: `⌈W/tile⌉ × ⌈H/tile⌉` tiles, at
  most 256 each way; `tile` 64–`AVIF_TILE_MAX` (16384), even under subsampled
  chroma; edge filled by repetition and cropped by the grid's size; **the
  picture's width (and height at 4:2:0) must be even under subsampled chroma**
  (MIAF 7.3.11.4.2; libavif refuses the file otherwise); three channels only
  (libheif writes alpha as an auxiliary *of each tile*); no gain map beside a
  grid. All refused by `encode.tiling`, checked right after the output size is
  known (`request::check_avif_tiling`, before pixel work) and again by the
  sink. `probe` reads a grid back (`HeifInfo::grid: Option<HeifGrid { columns,
  rows, tile_width, tile_height }>`) and `suggest_encode` restates it.
- **`Single` is refused past what AV1 decoders take by default**
  (`encode.tiling`): more than `AVIF_SINGLE_MAX_PIXELS` (16384², 268 MP) or a
  side over `AVIF_SINGLE_MAX_SIDE` (32768) — libavif 1.3.0's defaults (2026-10-03;
   the Apple check showed Apple's limits are not
  lower, so they stay). The 102 MP GFX100S frame is under both; its odd height
  makes a 4:2:0 grid impossible.
- **How the grid is written** (`heif_sys`, item 62): `heif_context_add_grid_image`,
  `heif_context_add_image_tile` per tile, `heif_context_set_primary_image` on
  the grid; every tile
  carries the ICC profile and `clli` (tile (0, 0) gives the grid its colour);
  **one encoder object per tile** (libheif 1.21's aom plug-in keeps every
  coded image's context until the encoder is released: one encoder held them
  all, 914 MB against 650 at 24 MP). The request's `cancel` is checked between
  tiles (`Cancelled { stage: "encode" }`, no file).
- **A grid costs its reader threads, and PIXL reads strictly**
  (`decode::heif::strict`, item 63): libheif keeps a dav1d decoder per tile
  with a thread per core each, and past the process's thread limit libheif's
  default returns the missing tiles green. PIXL makes that a `Decode` error
  naming the grid and its tile count. A host writing grids should use tiles of
  2048 or more.
- **libheif is opened once for the process** (`heif_sys::keep_open`, item
  73; `tests/heif_open.rs`).
- **Tested** (`tests/avif.rs`): a lossless grid is the picture exactly; a
  lossy grid is within its seams of the single image; a grid carries ICC,
  EXIF, XMP, `clli`; `probe` reads an iPhone's grid; the 102 MP frame as a
  4:4:4 grid of 4096 comes back at 44.2 dB (q90 speed 9); every layout refusal
  by field; a cancel between tiles leaves no file; a grid of 247 tiles reads
  back exactly or is a decode error, never another picture.
- **Read by others** (`ci/avif-interop/`, by hand; its README has the
  figures): every file (sRGB, P3 by ICC and by `nclx`, 10/12-bit, 4:4:4 and
  4:2:0, lossless identity, grid, alpha, PQ, HLG, one- and three-channel
  `tmap`, 102 MP, 16384², 32768 wide) opens in libavif 1.3.0 and libheif
  1.23.5 at default limits; libheif's decode is PIXL's (exact at 8 bits, one
  code at 10/12), libavif's within one code on 4:4:4 (its own 4:2:0 upsampling
  differs); metadata comes out as the source's bytes; libavif tone maps PIXL's
  gain maps as PIXL does (MaxCLL 795 vs 797). Items 66 and 67 were found this
  way. **On Apple's devices** (checked 2026-10-03, macOS 27
  Preview/ImageIO/Core Image, Safari, Chrome, iPhone; `device-compare.sh`):
  every file opens at the size written; descriptions read as written; SDR
  renders within 0.3 of an 8-bit code; PQ/HLG shown in HDR with the `clli`'s
  headroom; ISO gain maps applied as PIXL does (0.017 stops); the one-channel
  map looked faded (see Gain maps, Writing). ImageIO ignores the `iptc` item;
  PIXL keeps writing it and reporting `iptc: true`.
- **Measured** (`ci/avif-measure.py` → `docs/avif/*.csv`, 800
  encodes, SSIMULACRA2 and Butteraugli; `docs/avif/README.md` names the
  binaries). Conclusions:
  - `Iq` is the smallest at a given quality on photographs, by 7–13%
    (SSIMULACRA2) or 3–7% (Butteraugli); `Psnr` is never the smallest.
  - Against x265 HEIC the metrics disagree on photographs: at the same
    SSIMULACRA2 AVIF `Iq` is 4–10% smaller, at the same Butteraugli level
    (±7%); 10–20% smaller on screen captures and the HDR fixtures. The honest
    claim: "about the same size as HEVC on photographs, smaller on graphics",
    faster and with less memory. x265's scale reaches higher (HEIC q80–95
    scores 90.4–91.5; AVIF q95 stops at 89.7, 90.7 at 4:4:4).
  - 4:4:4 costs 2–3% more bytes and 44% more memory for about one point.
  - Speed: at the same score speed 9 is 9–10% larger than 6; speed 3 3–7%
    smaller for 5–10× the time; speeds 0–2 write nearly the same file as 3.
  - Tiling: a grid is 0.2–2.5% larger and slower, scores the same, and takes a
    fifth of the memory at 2048 (the 102 MP frame: 3.86 GB as one image,
    0.78 GB in tiles of 2048). Below 2048 nothing more is saved and the reader
    pays.
  - **The pairs Playroom should offer** (the host's choice; the measured
    points): `Iq`, 4:2:0, speed 6 — quality 50 (2.26 MB, 70.5), 70 (4.30 MB,
    82.0), 80 (5.49 MB, 86.2), 90 (7.01 MB, 88.9), from an 8.04 MB JPEG in
    about 2 s; speed 9 for a quick or batch export (0.4–0.6 s); 4:4:4 for
    screen captures and graphics; nothing above quality 90 (q95: 8.31 MB for
    89.7) and nothing below speed 4.

### Metadata

Blobs are normalised to their bare payload (EXIF as a raw TIFF blob, ICC as a
raw profile, XMP as a raw packet, IPTC as a raw IIM stream) and copied
**verbatim** — never parsed, rewritten or "fixed", with one exception: a
JPEG's extended XMP is a second XML document, so its `rdf:Description`
elements are moved into the main packet's `rdf:RDF` (with the namespaces
declared around them) and `HasExtendedXMP` is dropped; packets that cannot be
merged are a `Metadata` error. Container wrappers (JPEG's
`Exif\0\0`, the 4-byte TIFF offset JXL prepends, the Photoshop resource block
around IPTC in APP13) are applied at each boundary.

| Sink | EXIF | ICC | XMP | IPTC | CICP |
|---|---|---|---|---|---|
| JXL | `Exif` box | `JxlEncoderSetICCProfile` | `xml ` box | — | colour encoding |
| JXL repack | all APPn markers, inside the reconstruction data | ditto | ditto | ditto | — |
| JPEG | APP1 | APP2 (split as needed) | APP1 | APP13 `8BIM` 0x0404 | via ICC |
| PNG | `eXIf` | `iCCP` | `iTXt` | — | `cICP` (+ `cLLI`), spliced in after IHDR |
| AVIF | `add_exif_metadata` (the bare TIFF block, at offset 0) | `set_color_profile_raw` | `add_xmp_metadata` | `iptc` item (libheif's proposed convention: libheif and PIXL read it; exiftool, libavif and Apple's ImageIO do not) | raw `nclx` box |
| TIFF | IFD0 tags + `Exif`/`GPS` sub-IFDs | tag 34675 | tag 700 | tag 33723 | via ICC |
| WebP | `EXIF` chunk | `ICCP` chunk | `XMP ` chunk | — | via ICC |
| DNG | the camera's own: IFD0 + `Exif`/`GPS` sub-IFDs, the MakerNote as `DNGPrivateData` | — | — | — | — |
| Linear DNG | IFD0 + `Exif`/`GPS` sub-IFDs | — (ColorMatrix1) | tag 700 | — | — |

TIFF is the one container where EXIF is the file's own directory: `src/exif.rs`
re-serialises the photographic IFD0 tags and the Exif and GPS sub-IFDs both
ways. Reading is its own (`exif::read`: any byte order, each entry's type and
count kept — the `tiff` crate refuses a directory with no image; the values
copied may total at most four times the data, so overlapping entries are
refused); writing is the
`tiff` crate's encoder (`extra_directory`, `write_entry_bytes`). The bytes
differ; every value compares equal (`tests/conversions.rs`), and libtiff and
exiv2 read the result. A RAW's EXIF for a developed frame is
`raw::exif::developed` (TIFF/EP IFD0 EXIF tags moved to the Exif IFD), through
`exif::blob_from_fields`, without the MakerNote (item 49) and without an
orientation tag (the pixels are already turned).

`MetadataPolicy::icc` governs the ICC profile, CICP and luminance signalling
together (they answer the same question). A sink with no place for a block
reports it `false` in `metadata_written` (PNG, WebP and JXL for IPTC). A JPEG XL
always states a colour, so `icc: false` is refused (`metadata.icc`) unless the
samples are sRGB, by CICP or by the profile's content. A JPEG's
`Subsampling::Grey` over RGB pixels is refused (`encode.subsampling`) while a
profile would be attached: one component cannot carry an RGB profile. Lossless
WebP keeps the colour under fully transparent pixels (`exact`). Two sinks
cannot honour an arbitrary policy and say so: **DNG** always carries the camera
metadata (`MetadataPolicy::dng()`), and the two **bit-exact paths** cannot drop
anything (`MetadataPolicy::preserve_all()`).
