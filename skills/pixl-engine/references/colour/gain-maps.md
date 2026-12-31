# Gain maps

Up: [index](index.md). Related: [master](master.md), [hdr](hdr.md), [convert](../convert/index.md), [analysis](../analysis/index.md).
Full docs: docs/engine/gain-maps.md, docs/engine/master.md (the way out). Example tests: tests/gainmap.rs, tests/heic.rs, tests/master.rs.

PIXL reads ISO 21496-1 (HEIF `tmap`, JPEG APP2), Adobe's `hdrgm` XMP and Apple's legacy HDR gain map (as Core Image applies it), applies one at any display headroom, and writes UltraHDR JPEG and AVIF `tmap` files. Don't parse MPF or XMP yourself, and don't apply a map in JS.

## Reading: Base or Apply

Use: `SourceInfo.gain_map` (`GainMapInfo`: kind, width, height, channels, base_headroom_stops, alternate_headroom_stops), `GainMapMode` `'Base'` | `{ Apply: { headroom_stops, signal } }` (src/gainmap/mod.rs), `GainMapRead` (src/gainmap/mod.rs; the decode's internal reading record: kind, headroom_stops, weight, alternate_headroom_stops, map size).

A gain-map file holds two renditions and neither is the obvious one, so `gain_map` is required exactly when the source carries a map and refused otherwise, on every render. `'Base'` reads the base (usually SDR) and drops the map. `Apply` lifts the base by the map at a display headroom of `headroom_stops` (weight `clamp((H - base) / (alternate - base), 0, 1)`), giving a linear frame whose 1.0 is the base's white that behaves as a PQ/HLG source: `hdr` is required and says what that white stands for.

```js
const { report: info } = await pixl.probe({ source: { Path: '/photos/ultrahdr.jpg' } })
const map = info.gain_map            // null: no map, send gain_map: null
await pixl.convert({
  /* ...the rest of the request: ../convert/index.md#the-whole-request */
  input: 'Jpeg',
  encode: { Avif: { quality: 70, lossless: false, bit_depth: 10, chroma: 'Half', speed: 6, matrix: 'Bt2020Ncl', gain_map: null, threads: 8, tune: 'Iq', tiling: 'Single' } },
  pixel: { depth: 'Sixteen', channels: null },
  color: 'Preserve',
  gain_map: { Apply: { headroom_stops: map.alternate_headroom_stops ?? displayStops, signal: 'Rec2100Pq' } },
  hdr: { reference_white_nits: 203, peak_nits: 10000, limit: 'Clip' },
})
```

Traps:
- Always `probe` first: a missing `gain_map` on a file with one, or a stated one on a file without, is `InvalidRequest` on `gain_map`.
- `headroom_stops` is the display's headroom in stops (`log2(P / W)`), not a multiplier; the file's `alternate_headroom_stops` gives the full lift.
- Refused with `Apply`: `hdr` missing; a negative headroom (`gain_map.headroom_stops`); an SDR `signal` (`gain_map.signal`); `Assign` (`gain_map`); `Expand` (`color`); `ToneMap` into an HDR space (`color`); `source_peak: 'FromFile'` (`color.source_peak`); `decode_reduce`; the AI analyses (send `'Base'`).
- Under `ToneMap` to SDR, `Apply` and `hdr` are allowed together (the one case `ToneMap` takes `hdr`): it renders as a PQ export of the applied file would.
- Under `Master` send `gain_map: null`: the master reads the map itself at the file's own headroom ([master](master.md)).
- An iPhone 17 HEIC holds both an ISO map and Apple's legacy map; it is read as ISO. Older iPhones carry only the legacy one; both read.

## Writing a gain map beside `sdr`

Use: `GainMapEncode { scale, channels, quality, gamma, offset_sdr, offset_hdr, gain_min_log2, gain_max_log2, hdr_capacity_min, hdr_capacity_max }` (src/gainmap/mod.rs) on `Encode` `Jpeg` / `Avif` `gain_map`, `SdrRendition` (src/request.rs), `EncodeGainMapFile` (src/graph/nodes/pipeline/encode_gain_map_file.rs).

With an HDR master on the request (see [hdr](hdr.md#an-sdr-rendition-beside-an-hdr-master-sdr)), `sdr` makes the SDR base and `encode.gain_map` the map from master to base: an UltraHDR JPEG (XMP, ISO block and MPF) or an AVIF with a `tmap` item.

```js
await pixl.convert({
  /* ...the rest of the request: ../convert/index.md#the-whole-request */
  input: 'Heif',                        // a PQ HEIC
  pixel: { depth: 'Eight', channels: null },
  color: 'Preserve',
  hdr: { reference_white_nits: 203, peak_nits: 1000, limit: 'Clip' },
  sdr: { to: 'Srgb', operator: 'Bt2390', mode: 'PerChannel', source_peak_nits: 1000, target_peak_nits: 203, gamut: 'Compress', intent: 'RelativeColorimetric', black_point_compensation: true, grade: null },
  encode: {
    Jpeg: {
      quality: 95, subsampling: 'None', optimize: true,
      gain_map: {
        scale: 1, channels: 3, quality: 95, gamma: 1, offset_sdr: 1 / 64, offset_hdr: 1 / 64,
        gain_min_log2: -2, gain_max_log2: 3, hdr_capacity_min: 0, hdr_capacity_max: 3,
      },
    },
  },
  metadata: { exif: true, icc: true, xmp: true, iptc: true },
})
// graph: EncodeGainMapFile's NodeReport.detail states the map's size, channels and bytes
```

Traps:
- `encode.gain_map` is valid only with `sdr` and `metadata.icc: true`; never under `Master` (`encode.gain_map`), which writes its own fitted map.
- The map range is yours: samples outside `gain_min_log2..gain_max_log2` are clamped and counted. Widen the range if the written map clips, or use `Master`, which fits it.
- A one-channel map restores luminance only. Beside a `PerChannel` (or any hue-moving) rendition write `channels: 3`, or the HDR looks faded.
- `scale` divides the map's size (`ceil(size / scale)`); the master writes full size (`scale: 1`), since a half-size map rebuilds edges up to a stop off.
- `channels: 3` with a grey output (`pixel.channels` 1 or 2) is refused: write `channels: 1` for grey.
- DNG 1.7 gain maps (ProRAW's) are not read yet.
