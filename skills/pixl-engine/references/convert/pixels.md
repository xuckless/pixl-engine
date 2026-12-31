# Size, depth, channels and rounding

Up: [index](index.md). Related: [encoders](encoders.md), [what convert did](what-happened.md), [geometry](../geometry/index.md) (crop, rotate), [ai](../ai/index.md) (`Resampler: 'Ai'`), [colour](../colour/index.md).
Full docs: docs/engine/formats.md (A reduced JPEG decode), docs/engine/pitfalls.md (items 12, 13, 22), src/request.rs (`Resize`, `Resampler`, `PixelSpec`, `Depth`, `Dither`, `DecodeReduce`). Example tests: tests/conversions.rs, tests/preview_probe.rs, tests/pixels_sink.rs.

PIXL resizes, converts depth and channel count, dithers and decodes JPEGs at reduced size inside the same float pass as everything else, and rounds once. Don't resize or re-quantise its output with another library, and don't split one conversion into several `convert` calls through 8-bit files.

## Resize and resampler

Use: `Resize`, `Resampler` (src/request.rs).

`resize` is `'None'`, `{ Exact: { width, height } }` or `{ Scale: { factor } }` (both axes, rounded to the nearest pixel). It applies to the frame after framing's crop. `resampler` is `'Nearest' | 'Bilinear' | 'CatmullRom' | 'Lanczos3' | 'Ai'`, required even with `'None'` (then ignored). Every resample is in linear light with premultiplied alpha.

```js
// A 2048-px-long-side preview, aspect kept: compute the size from probe's (oriented) frame.
const s = 2048 / Math.max(info.width, info.height)
const fields = { resize: { Scale: { factor: s } }, resampler: 'Lanczos3' }
```

Traps:
- `Exact` takes both sides as given; it does not keep the aspect. Crop first with `framing` ([geometry](../geometry/index.md)) or use `Scale`.
- With `framing: null` the frame is not turned (the EXIF tag rides along). `probe`'s `width`/`height` are the stored frame; `orientation` is what is still to apply (1 for a HEIF or RAW, already upright). Turning it is `framing.orientation` ([geometry](../geometry/index.md)); size from the turned frame then.
- `'Ai'` needs `upscaler` and the `enhance` build; without it the request is `NotImplemented`, never Lanczos instead: [ai](../ai/index.md).

## Depth and channels

Use: `PixelSpec`, `Depth` (src/request.rs).

`pixel: { depth, channels }` is an explicit conversion. `depth` is `'Eight' | 'Sixteen' | 'F32'`, `channels` 1 grey, 2 grey + alpha, 3 RGB, 4 RGBA; `null` keeps the source's. PIXL never converts either on its own: an encoder that cannot take the buffer is refused by the `pixel` field that would fix it.

```js
// A 16-bit RGBA PNG source into a JPEG: say what to drop.
const fields = { pixel: { depth: 'Eight', channels: 3 }, encode: { Jpeg: { quality: 90, subsampling: 'Quarter', optimize: true, gain_map: null } } }
```

Traps:
- Don't expect alpha to be dropped or 16 bits halved silently: it is `Unsupported` until you state `channels` or `depth`.
- A float frame (a RAW `Scene` develop, a float TIFF) with `depth: null` into a sink without floats is refused by `pixel.depth`. Float sinks: TIFF, `LinearDng`, `Pixels` (`'F16'`/`'F32'`), the master cache.
- PixlRGB output is refused at 8 bits wherever PIXL converts into it (`pixel.depth`): [colour](../colour/index.md).
- `'F32'` samples are unbounded (above 1.0 and below 0.0 are kept, never clamped).

## Dither

Use: `Dither` (src/request.rs).

`dither` is `'None'` (round to nearest; reproducible sample for sample) or `{ TriangularNoise: { seed } }`: ±1 output step of triangular noise before rounding, which breaks up banding at 8 bits. The seed is yours, so the output is reproducible. It engages only on paths through floats (a grade, a tone map, a linear resample, a model); alpha is never dithered.

```js
const fields = { pixel: { depth: 'Eight', channels: null }, dither: { TriangularNoise: { seed: 1 } } }
```

Traps:
- With `pixel.depth: 'F32'` (or a float frame kept float) any dither is refused by `dither`: nothing rounds.
- There is no engine-picked seed; a fixed seed per export keeps re-exports identical.

## One rounding

Use: `EncodeFile` (src/graph/nodes/pipeline/encode_file.rs), `LossReport` (src/request.rs; retained on `TranscodeReport` for the byte-exact transcodes, which round nothing).

Every path rounds once, straight to the output depth: decode, enhance, lens, retouch, grade, framing, resize, sharpening, overlays and the colour transform all happen in one `f32` excursion. Into `'F32'` nothing rounds. In the graph the sink node (`EncodeFile`) is the one rounding; the old `ConvertReport.loss` is gone.

```rust
// graph: the EncodeFile node's detail states encoder, dimensions, depth and bytes.
// A single convert doing decode -> grade -> resize -> encode rounds once at that sink.
```

Traps:
- Don't build a pipeline of converts through 8-bit PNGs (decode, then grade, then resize): each is another rounding. State every step in one request; for a reusable intermediate, keep it float (`Tiff` at `'F32'`) or use the master cache ([colour](../colour/index.md)).

## Reduced JPEG decode

Use: `DecodeReduce` (bindings/node/types.d.ts), `ConvertRequest.decode_reduce`, `RawPreview.reducible` (bindings/node/types.d.ts).

`decode_reduce: 'Half' | 'Quarter' | 'Eighth'` decodes a JPEG through libjpeg-turbo's scaled IDCT, to `ceil(w / d) × ceil(h / d)`. It is the decode, not a resample: everything after (framing, `resize`, normalised geometry) treats the reduced frame as the source. Honoured for `input: 'Jpeg'` and a camera format's JPEG preview under `raw: 'EmbeddedPreview'` (check `probe`'s `raw_previews[i].reducible`).

```js
// A 512-px grid thumbnail of a 6000 × 4000 JPEG: decode at 1/8, then resize the 750 × 500 frame.
const fields = { decode_reduce: 'Eighth', resize: { Exact: { width: 512, height: 341 } }, resampler: 'Lanczos3' }
```

Traps:
- Refused by `decode_reduce` for every other decoder, a lossless JPEG, a DNG's or a bitmap preview, the bitstream repacks, a master cache, `enhance[0]: JpegReconstruct` and `gain_map: { Apply }` (read the base, `'Base'`).
- Carried EXIF still states the full-size dimensions (PIXL never rewrites tags).
- Size the thumbnail from the preview's size in `raw_previews`, not the sensor's `width`/`height`.
