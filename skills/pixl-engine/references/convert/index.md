# convert

Up: [SKILL.md](../../SKILL.md). Related: [node](../node/index.md), [analysis](../analysis/index.md), [colour](../colour/index.md), [grade](../grade/index.md).
Full docs: docs/engine/surface.md (The surface), docs/engine/formats.md, docs/integration.md (sections 4.2, 5, 6), src/request.rs (`ConvertRequest`). Example tests: bindings/node/__test__/smoke.test.mjs, tests/conversions.rs.

`convert` is the one call that decodes, develops, enhances, corrects, grades, frames, resizes, encodes and writes, in one float pass with one rounding, and reports what it did. Don't chain decoders, resize libraries, colour libraries or encoders around it; state the step as a field.

- [encoders.md](encoders.md): `encode` per format, the bit-exact paths.
- [pixels.md](pixels.md): resize and resampler, `pixel` depth and channels, dither, one rounding, `decode_reduce`.
- [metadata.md](metadata.md): `metadata`, what each sink carries, orientation.
- [what-happened.md](what-happened.md): reading the report.

## The whole request

Use: `convert` (bindings/node/lib.d.ts), `ConvertRequest` (bindings/node/types.d.ts); fields in src/request.rs.

Every field written out: JPEG to an 8-bit AVIF at half size. The required fields are `source`, `sink`, `input`, `resize`, `resampler`, `pixel`, `encode`, `metadata`, `color`, `dither`, `threads`; the rest are `null` when unused.

```js
const pixl = require('@xuckless/pixl-engine')

const { report: info } = await pixl.probe({ source: { Path: '/photos/IMG_0042.jpg' } })
const { report, objects } = await pixl.convert({
  source: { Path: '/photos/IMG_0042.jpg' },
  sink: { Path: '/out/IMG_0042.avif' },       // or 'Bytes': objects.file is a Buffer
  input: info.input,                          // 'Jpeg': from probe, never from the extension
  resize: { Scale: { factor: 0.5 } },         // 'None' | { Exact: { width, height } } | { Scale: { factor } }
  resampler: 'Lanczos3',                      // Nearest | Bilinear | CatmullRom | Lanczos3 | Ai
  pixel: { depth: 'Eight', channels: null },  // null keeps the source's
  encode: {
    Avif: {
      quality: 70, lossless: false, bit_depth: 8, chroma: 'Half', speed: 6,
      matrix: 'Bt709', gain_map: null, threads: 4, tune: 'Iq', tiling: 'Single',
    },
  },
  metadata: { exif: true, icc: true, xmp: true, iptc: true },
  color: 'Preserve',                          // ../colour/index.md
  raw: null,                                  // required for input 'Raw': ../raw/index.md
  decode_reduce: null,                        // 'Half' | 'Quarter' | 'Eighth' (JPEG only): pixels.md
  upscaler: null,                             // with resampler 'Ai': ../ai/index.md
  grade: null,                                // ../grade/index.md
  dither: 'None',                             // or { TriangularNoise: { seed } }
  hdr: null,                                  // ../colour/index.md
  sdr: null,                                  // ../colour/index.md
  gain_map: null,                             // required when info.gain_map is set: ../colour/index.md
  threads: 4,                                 // 1–1024, this call's own; same bytes at any count
  limits: { max_pixels: 200_000_000, max_side: 32768 },
  framing: null,                              // ../geometry/index.md
  region: null,                               // ../grade/index.md
  inspect: null,                              // ../grade/index.md
  overlays: null,                             // ../grade/index.md
  enhance: null,                              // ../ai/index.md
  lens: null,                                 // ../geometry/index.md
  retouch: null,                              // ../geometry/index.md
  output_sharpen: null,                       // ../grade/index.md
  measure: null,                              // ../analysis/measure.md
}) // then the objects ('models/x', cancel) and { signal }: ../node/index.md
```

Traps:
- `input` names the decoder; `convert` never sniffs. A wrong one is `FormatMismatch`, not a reroute. Take it from `probe`: [probe](../analysis/index.md#probe-what-is-this-file).
- An unknown field is refused by `request`. `linear_resample`, `grade_device` and `hold_refines` are gone since 0.22.0: every resize is in linear light, and a render's device is `render`'s `placement`.
- `raw` is required exactly when `input` is `'Raw'` and the target is not DNG, and must be `null` otherwise; `gain_map` is required exactly when `probe` reported one (but refused under `Master`). Neither is optional in practice.
- Fields are not independent switches: `grade`, `lens`, `retouch`, `overlays`, `enhance` and `output_sharpen` each force the float pass and are refused on the bitstream copies (`JxlJpegRepack`, `JpegFromJxl`, `Dng`). The error names the field.
- `convert` runs on the CPU and draws one file. For a GPU, a cache, a second output or a measurement, take the request's graph: [graph](../node/graph.md).

## Sources and sinks

Use: `Source`, `Sink` (bindings/node/types.d.ts), `probe` (bindings/node/lib.d.ts).

`source` is `{ Path }`, or bytes attached as the object `source`. `sink` is `{ Path }` or `'Bytes'` (the file comes back as `objects.file`, a `Buffer`). A path sink is written whole or not at all: to a temporary file beside the target, flushed, then renamed over it.

```js
const { file } = (await pixl.convert({ ...request, sink: 'Bytes' })).objects // a preview kept in memory
```

Traps:
- Prefer `{ Path }` sources: `{ Bytes }` crosses as a JSON array of numbers ([buffers](../node/index.md#buffers-and-typed-arrays)).
- A cancelled or failed call leaves no file and no partial file. A process killed mid-write can leave one `.<name>.pixl-<pid>-<n>.tmp` beside the target; sweep that pattern at start-up.
- A rename makes a new file: ownership, extended attributes and other hard links to the old file are not carried. On Windows a target held open without delete sharing fails with `Io`.
- `encode: { Pixels }` needs `sink: 'Bytes'`: [pixels sink](encoders.md#pixels-raw-samples).
- Don't write the output yourself from a `Bytes` sink just to get "atomic" writes; a `{ Path }` sink already is.

## Limits

Use: `Limits` (bindings/node/types.d.ts, src/limits.rs).

`limits: { max_pixels, max_side }` is the largest picture the request may decode or make. Each decoder's header is checked before a pixel buffer is allocated, and a picture past either bound is `TooLarge` naming what brought it in (`source`, `gain_map`, `overlays[0].source…`, a mask raster, `resize`, `enhance[i]`, `upscaler.scale`). `null` checks nothing. `render`, the imports and `RawNoise` take the same field.

```js
const limits = { max_pixels: 200_000_000, max_side: 32768 } // set on every request that reads a user's file
```

Traps:
- Without `limits`, a forged header can ask for tens of gigabytes and the OS kills the host. Set it on every untrusted file.
- A zero bound is refused (`limits.max_pixels`, `limits.max_side`); exactly at a bound passes.
- Don't check sizes yourself from `probe` and skip `limits`: a gain map, an overlay or a model's grid has its own size that `probe` of the source does not show.
- A cap never changes the output: `null`, a generous cap and a cap at exactly the picture's size write the same bytes.
