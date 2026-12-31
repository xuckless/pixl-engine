# Encoders

Up: [index](index.md). Related: [pixels](pixels.md), [metadata](metadata.md), [suggestEncode](../analysis/index.md#suggestencode-match-the-sources-encoding), [raw](../raw/index.md) (DNG), [colour](../colour/index.md) (gain maps, master cache).
Full docs: docs/engine/formats.md (Format matrix, Encoder parameters, AVIF), src/request.rs (`pub enum Encode`). Example tests: tests/conversions.rs, tests/avif.rs, tests/pixels_sink.rs, bindings/node/__test__/smoke.test.mjs.

PIXL writes JPEG, PNG, AVIF, JPEG XL, TIFF, WebP, DNG and raw samples itself, with every encoder knob stated and refused by field. Don't post-process its output with another encoder (sharp, imagemagick) or re-encode to "fix" a setting. **Quality and effort are different axes**: quality (or distance) decides what survives; effort, speed and method only decide how long the encoder works. "Best" is distance 0, quality 100 or lossless, never effort 1.

Each `encode` below is a value for the request's `encode` field. The rest of the request: [the whole request](index.md#the-whole-request).

## JPEG

Use: `Encode` (bindings/node/types.d.ts; `Encode::Jpeg`, `Subsampling` in src/request.rs).

8-bit, 1 or 3 channels, sides up to 65535. `subsampling`: `'None'` 4:4:4, `'Half'` 4:2:2, `'Quarter'` 4:2:0, `'Grey'`. `optimize` (Huffman) costs time, never pixels.

```js
const encode = { Jpeg: { quality: 90, subsampling: 'Quarter', optimize: true, gain_map: null } }
```

Traps:
- An RGBA or 16-bit buffer is refused, never flattened: state `pixel: { depth: 'Eight', channels: 3 }` ([pixels](pixels.md#depth-and-channels)).
- `gain_map` writes an UltraHDR JPEG and needs `sdr` over an HDR master: [colour](../colour/index.md).

## PNG

Use: `Encode::Png`, `PngCompression`, `PngFilter` (src/request.rs).

Lossless, 8 or 16-bit, 1–4 channels. `compression` `'Fast' | 'Balanced' | 'Best'`; `filter` `'NoFilter' | 'Sub' | 'Up' | 'Average' | 'Paeth' | 'Adaptive'`. Writes `cICP` (so it can carry PQ/HLG) beside an ICC profile; no IPTC.

```js
const encode = { Png: { compression: 'Balanced', filter: 'Adaptive' } }
```

## AVIF

Use: `Encode::Avif`, `Chroma`, `YCbCrMatrix`, `AvifTune`, `AvifTiling` (src/request.rs).

The one HEIF-family export (HEIC is read, never written). 8/10/12-bit, 3 or 4 channels. `chroma` `'Half'` 4:2:0, `'Wide'` 4:2:2, `'Full'` 4:4:4; `matrix` `'Bt601' | 'Bt709' | 'Bt2020Ncl' | 'Identity'`; `tune` `'Psnr' | 'Ssim' | 'Iq'`; `speed` 0–9 (0 slowest, smallest); `threads` 1–64, the AV1 encoder's own; `tiling` `'Single'` or `{ Grid: { tile } }`.

```js
// The measured photo pairs: Iq, 4:2:0, speed 6, quality 50 / 70 / 80 / 90; speed 9 for quick exports.
const encode = { Avif: { quality: 80, lossless: false, bit_depth: 8, chroma: 'Half', speed: 6,
  matrix: 'Bt709', gain_map: null, threads: 4, tune: 'Iq', tiling: 'Single' } }
```

Traps:
- `bit_depth` 10 or 12 needs a 16-bit buffer (`pixel.depth: 'Sixteen'`); 8 needs `'Eight'`.
- `lossless: true` needs `chroma: 'Full'` and refuses `tune: 'Iq'`; it is lossless of the decoded pixels only with `matrix: 'Identity'` (also `'Full'` only); any other matrix rounds RGB to Y/Cb/Cr.
- The tunes put `quality` on different scales: a preset is a (tune, quality) pair. Nothing is gained above quality 90 or below speed 4.
- `threads: 1` writes a different file from 2 or more; use 2+ for reproducible bytes.
- `'Single'` is refused past 16384 × 16384 pixels or a 32768 side (`encode.tiling`): use `{ Grid: { tile: 2048 } }` (64–16384). A grid is three channels only, no gain map, and needs an even width (and height at 4:2:0) under subsampled chroma. Tiles under 2048 cost readers a thread pool per tile.
- `'Iq'` on an encoder without it is `EncoderUnavailable` naming `encode.tune`, never skipped.

## JPEG XL

Use: `Encode::JxlLossy`, `Encode::JxlLossless` (src/request.rs).

8 or 16-bit, 1–4 channels. `JxlLossy.distance` is Butteraugli distance 0–25 (0 mathematically lossless, about 1 visually lossless). `effort` 1–9 buys density for time. `JxlLossless` writes grey, grey + alpha, RGB or RGBA bit-exact, alpha straight.

```js
const lossy = { JxlLossy: { distance: 1.0, effort: 7, threads: 4 } }
const lossless = { JxlLossless: { effort: 7, threads: 4 } }
```

Traps:
- JXL holds one colour description: with an ICC profile written, no CICP is written beside it. No IPTC.
- A JPEG source to JXL wants the repack below, not `JxlLossless` of the decoded pixels (larger, and not the original).

## Bit-exact paths

Use: `Encode::JxlJpegRepack`, `Encode::JpegFromJxl` (src/request.rs).

Only these two reproduce their source byte for byte, and they are inverses. `JxlJpegRepack` (JPEG to JXL, smaller and reversible) needs `input: 'Jpeg'`, `resize: 'None'`, `pixel` all `null`, no pixel work and every metadata flag `true`. `JpegFromJxl` (a unit variant) recovers the original JPEG from a repacked JXL, also with every metadata flag `true`.

```js
const repack = { JxlJpegRepack: { effort: 7, threads: 4 } }
const back = 'JpegFromJxl' // input: 'Jxl'
```

Traps:
- `JpegFromJxl` on a JXL without JPEG reconstruction data is `Unsupported`, never a quiet re-encode; use `Jpeg` to re-encode pixels.
- Any grade, lens, retouch, overlay, enhance, resize or `measure` is refused on these paths by its field; they copy a bitstream and never decode.
- Everywhere else "lossless" means lossless of the decoded pixels: a JPEG to PNG keeps every decoded sample, not the JPEG.

## TIFF and WebP

Use: `Encode::Tiff`, `TiffCompression`, `Encode::WebP` (src/request.rs).

TIFF: lossless, `compression` `'None' | 'Lzw' | 'Deflate'`, 8/16-bit or 32-bit float, 1–4 channels: the one float file sink. WebP: 8-bit, 3 or 4 channels, sides up to 16383, `quality` 1–100 or `lossless`, `method` 0–6 (6 smallest); lossy WebP is always 4:2:0.

```js
const tiff = { Tiff: { compression: 'Deflate' } }
const webp = { WebP: { quality: 80, lossless: false, method: 6 } }
```

Traps:
- A grey source into WebP is refused: state `pixel.channels: 3`. WebP and PNG have no place for IPTC.
- Animated WebP sources are refused, never reduced to a frame.

## DNG, linear DNG and the master cache

Use: `Encode::Dng`, `Encode::LinearDng`, `Encode::MasterCache` (src/request.rs).

`Dng` writes a RAW source's mosaic (RAW input only); `LinearDng` writes any rendered frame as linear raw (3 channels, `'Sixteen'` or `'F32'`, a linear colour with known primaries). Both are owned by [raw](../raw/index.md). `MasterCache { effort, threads }` needs `color: { Master }` and every metadata flag: [colour](../colour/index.md).

## Pixels: raw samples

Use: `Encode::Pixels`, `PixelSample` (src/request.rs), `EncodeFile` (src/graph/nodes/pipeline/encode_file.rs).

Samples with no container, for a display surface: interleaved, little-endian, rows packed, alpha straight. `sample` must match the buffer: `'U8'` with `'Eight'`, `'U16'` with `'Sixteen'`, `'F16'` or `'F32'` with `'F32'`. `sink: 'Bytes'` only. There is no `PixelsReport`: the bytes are described by the request's colour policy/signal (graph: `EncodeFile.signal`), and the graph's `EncodeFile` node detail reports the encoder name, dimensions, depth and byte count.

```js
const { objects } = await pixl.convert({ ...request, sink: 'Bytes', pixel: { depth: 'Eight', channels: 4 },
  encode: { Pixels: { sample: 'U8' } } })
// r's bytes are the written file (ConvertGraphReport.written in Rust); layout is row-major RGBA8 per pixel.
```

Traps:
- A `{ Path }` sink is refused: a file would outlive its colour description.
- PQ pixels are the PQ signal; keep the request's HDR signal / CICP description, not sRGB. HDR drafts: [colour](../colour/index.md).
- `'F16'` rounds (past ±65504 a sample becomes ±infinite and is refused); the others copy.
