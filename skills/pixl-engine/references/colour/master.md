# The master: ColorPolicy::Master

Up: [index](index.md). Related: [master cache](master-cache.md), [hdr](hdr.md), [gain maps](gain-maps.md), [raw](../raw/index.md), [grade](../grade/index.md), [convert](../convert/index.md).
Full docs: docs/engine/master.md, docs/integration.md 4.3 and 4.5. Example tests: bindings/node/__test__/smoke.test.mjs, tests/master.rs, tests/gamut.rs.

PIXL's own path from any source (SDR, PQ, HLG, a gain-map file, a `Scene` RAW) to one linear master (1.0 = 203 cd/m²), held to a ceiling by its display tone map, gamut compressed, and written as SDR Display P3, PQ, a base with PIXL's gain map, or floats, by the sink. Don't build an SDR/HDR export pipeline out of `ToneMap`, `Expand` and `encode.gain_map` for a photo editor: this is it.

## One master, out by the sink

Use: `ColorPolicy` `Master { headroom, peak, ceiling, reach, look, float, companion }` (src/color/mod.rs), `Master`, `MasterPeak`, `MasterReach`, `Ceiling`, `MasterFloat` (bindings/node/types.d.ts), `HeadroomCeiling`, `DisplayToneMap`, `GamutCompression`, `MasterLook` (src/graph/nodes/pipeline/).

Every field is required:
- `headroom`: `false` gives SDR Display P3 with highlights rolled into white; `true` keeps what lies above white.
- `peak`: `'Measured'` (the 99.9th percentile at the egress) or `{ Nits: n }`.
- `ceiling`: with headroom, `'Peak'`, `{ Nits: 203..=10000 }` or `{ Display: {...} }` ([below](#a-preview-for-the-display-the-host-read)); `null` without.
- `reach`: `'Measured'` or `{ Stated: 1..=64 }` (the gamut compression's reach).
- `look`: `'Colorimetric'` or `{ Pixl: { version: 1 | 2 } }` ([the look](#the-look)).
- `float`: what a float sink gets ([below](#a-preview-for-the-display-the-host-read)).
- `companion`: `null` or an SDR thumbnail of the same render.

With `headroom: true` the sink decides the output: JPEG XL and PNG get Rec.2100 PQ; JPEG and AVIF get a Display P3 base plus PIXL's full-size three-channel gain map; a float sink (`Depth::F32` TIFF, `Pixels`) gets the master unrounded; WebP and an integer TIFF get the base alone (noted).

```js
// An UltraHDR JPEG from any source
await pixl.convert({
  /* ...the rest of the request: ../convert/index.md#the-whole-request */
  pixel: { depth: 'Eight', channels: null },
  encode: { Jpeg: { quality: 90, subsampling: 'None', optimize: true, gain_map: null } },
  metadata: { exif: true, icc: true, xmp: true, iptc: true },
  color: {
    Master: {
      headroom: true, peak: 'Measured', ceiling: 'Peak', reach: 'Measured',
      look: 'Colorimetric', float: 'LinearPixlRgb', companion: null,
    },
  },
  hdr: null, sdr: null, gain_map: null,
})
// graph: the master's node details (HeadroomCeiling, DisplayToneMap, GamutCompression, MasterLook)
// state the peak, ceiling, reach/moved and look pixels; nothing above white writes no map.
```

Traps:
- Refused beside it, each by field: `hdr`, `sdr`, `gain_map` (the master reads a source's map itself), `encode.gain_map` (it writes its own), `metadata.icc: false`, `resampler: 'Ai'`, the DNG sinks (`color`), an AVIF grid with headroom on (`encode.tiling`), a `ceiling` with headroom off or none with it on (`color.ceiling`), an unknown look version (`color.look`).
- PQ out is 16 bits: JPEG XL or PNG with `pixel.depth: 'Sixteen'` (8-bit is refused by `pixel.depth`). AVIF with headroom wants `bit_depth: 10` and `'Sixteen'`.
- A picture with nothing above white writes no gain map; the note says so. That is not a failure.
- Headroom off on an unedited photo is exactly its `ConvertTo` Display P3 (unresized, or resized with a kernel of positive weights such as `'Bilinear'`).
- A gain-map file with no stated headroom is `Unsupported "master of a gain-map file"`.

## A region renders as the whole does

Use: `MasterPeak` `{ Nits }`, `MasterReach` `{ Stated }` (bindings/node/types.d.ts).

The peak and the gamut reach are measured on the whole picture. A `region` (a zoomed preview) cannot measure them, so it states the full render's numbers, read from the earlier render's master node details (`HeadroomCeiling` states the peak/ceiling; `GamutCompression` states the reach).

```rust
// graph: a whole-frame render's HeadroomCeiling/GamutCompression details give the figures
// to restate as MasterPeak::Nits and MasterReach::Stated on a zoomed region render.
```

Traps:
- A region with `peak: 'Measured'` is refused by `color.peak`; with a measured reach where the gamut step runs, by `color.reach`.
- `gamut` is `null` where no gamut step ran (grey, an inspection); then the reach is not needed.

## A preview for the display the host read

Use: `Ceiling` `{ Display: { white_nits, peak_nits } }`, `MasterFloat` `'ExtendedLinearDisplayP3'` | `'LinearPixlRgb'`, `SdrCompanion` (bindings/node/types.d.ts); `RenderReport` (src/graph/render.rs, the `companion` output).

The engine never probes a display. The host reads the display's SDR white `W` and peak `P` and sends them; the ceiling becomes exactly `{ Nits: 203 * P / W }`, and a gain map's capacity is at most `log2(P / W)`. A live draft is F16 pixels in linear Display P3 (1.0 = SDR white), with an 8-bit SDR companion for the eyedropper and histogram.

```js
const { report, objects } = await pixl.convert({
  /* ...the rest of the request: ../convert/index.md#the-whole-request */
  encode: { Pixels: { sample: 'F16' } },
  pixel: { depth: 'F32', channels: null },
  color: {
    Master: {
      headroom: true, peak: { Nits: storedPeak }, reach: { Stated: storedReach },
      ceiling: { Display: { white_nits: W, peak_nits: P } },
      look: 'Colorimetric', float: 'ExtendedLinearDisplayP3',
      companion: { longest_side: 512, resampler: 'Bilinear' },
    },
  },
})
// graph: Written::Bytes holds the F16 samples; the "companion" output in RenderReport.outputs
// is the EncodeFile's encoded 8-bit Display P3 bytes (`Value::Encoded`).
```

Traps:
- Only `P / W` changes the picture. Where a platform gives only the headroom `H`, send `white_nits: 203, peak_nits: 203 * H`. `P <= W` is refused (`color.ceiling.peak_nits`): send `headroom: false` for an SDR display.
- `'ExtendedLinearDisplayP3'` is linear. macOS EDR takes it as it is; a `float16` canvas or WebGPU needs the sign-preserving sRGB curve applied by the host first (docs/integration.md 4.5), and WebGPU `toneMapping: { mode: 'extended' }`.
- `'LinearPixlRgb'` with headroom on is the working space; with headroom off it is Display P3 floats with the sRGB curve. The two values are not interchangeable.
- The companion is never enlarged and is RGBA when the output has alpha. Refused: grey, `inspect`, making a master cache (`color.companion`), `longest_side: 0`, `resampler: 'Ai'`.
- A RAW's master is `Scene` into floats ([raw](../raw/index.md)), never a `Develop` 16-bit TIFF, which clamps at 1.0.
- Chromium ignores JPEG XL's `intensity_target`; for a settled picture prefer AVIF with the master's map, or F16 pixels.

## The look

Use: `RawLook` `'Colorimetric'` | `{ Pixl: { version } }` (src/raw/look.rs), `MasterLook` (src/graph/nodes/pipeline/master_look.rs; its `NodeReport.detail` states pixels changed and pulled back).

PIXL's look is a colour table on any source and a tone curve on a `Scene` RAW only, run on the linear master after retouching and before the grade. Versions 1 ("natural plus", lifts white a little) and 2 (keeps white) both ship; versions are frozen, so a recipe reproduces. Playroom's choice: on for a RAW, off for other sources. The choice is the host's.

Traps:
- There is no default look. `'Colorimetric'` is the identity.
- A DCP's tone curve needs `look: 'Colorimetric'` and `headroom: false` ([raw camera colour](../raw/camera-colour.md)).
