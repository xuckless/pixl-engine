# HDR: PQ, HLG, tone mapping, expanding

Up: [index](index.md). Related: [master](master.md) (the built-in path), [gain maps](gain-maps.md), [policies](policies.md), [grade](../grade/index.md), [convert](../convert/index.md).
Full docs: docs/engine/colour.md (HDR, the limit, the SDR rendition, a RAW edited into headroom). Example tests: tests/hdr.rs, tests/tone_map_hue.rs, tests/raw_hdr.rs, tests/gainmap.rs.

PIXL decodes PQ and HLG to nits, tone maps (BT.2390, Hable, Reinhard, clip; per channel, max RGB or luminance), gamut maps, expands SDR into PQ/HLG, measures MaxCLL/MaxFALL and writes them. Don't implement an EOTF or a tone curve in JS. For a photo editor's output, prefer [Master](master.md), which makes these choices with the engine's own numbers; the policies here are for callers who state every number themselves.

## ToneMap: HDR down to SDR, or to another peak

Use: `ColorPolicy` `ToneMap { to, operator, mode, source_peak, target_peak_nits, gamut, intent, black_point_compensation }`, `ToneMapOperator`, `ToneMapMode`, `Peak`, `GamutMap` (src/color/mod.rs).

The one policy that takes a PQ/HLG source into SDR. Every judgement is a field:
- `operator`: `'Bt2390'` | `'Hable'` | `'Reinhard'` | `'Clip'`.
- `mode`: `'PerChannel'` (saturated highlights desaturate and turn hue), `'MaxRgb'` (keeps ratios, never passes white, darkens most), `'Luminance'` (keeps ratios, leaves a channel past white to `gamut`).
- `source_peak`: `{ Nits: n }` or `'FromFile'` (the file's MaxCLL/`mdcv`/`intensity_target`). For HLG it is the display peak the OOTF is evaluated for (1000 per BT.2100).
- `target_peak_nits`: what the output's white means: 100 for reference SDR, 203 for BT.2408 graphics white.
- `gamut`: `'Clip'` or `'Compress'` (a soft knee toward the target's boundary; needs a target with RGB primaries).

```js
const { report: info } = await pixl.probe({ source: { Path: '/photos/pq.heic' } }) // info.is_hdr === true
await pixl.convert({
  /* ...the rest of the request: ../convert/index.md#the-whole-request */
  encode: { Jpeg: { quality: 90, subsampling: 'None', optimize: true, gain_map: null } },
  pixel: { depth: 'Eight', channels: null },
  color: {
    ToneMap: {
      to: 'Srgb', operator: 'Bt2390', mode: 'MaxRgb',
      source_peak: info.peak_nits != null ? 'FromFile' : { Nits: 1000 },
      target_peak_nits: 203, gamut: 'Compress',
      intent: 'RelativeColorimetric', black_point_compensation: true,
    },
  },
  hdr: null,
})
```

Traps:
- `'FromFile'` is `InvalidRequest` when the file states no peak, and most PQ files don't. Check `info.peak_nits` first, as above.
- `hdr` is refused under `ToneMap` (the policy states its own luminances), except beside an applied gain map ([gain-maps.md](gain-maps.md#reading-base-or-apply)).
- `to: 'Rec2100Pq' | 'Rec2100Hlg'` is a remaster from `source_peak` to `target_peak_nits`, and needs a sink that can say PQ/HLG: JPEG XL, AVIF or PNG (`Unsupported` otherwise).
- Hue on saturated highlights: `PerChannel` turns it most (up to about 16 degrees measured), `MaxRgb` least. The choice is yours; there is no default.

## Expand: SDR into PQ or HLG

Use: `ColorPolicy` `Expand { to, operator, peak_nits, limit }`, `ExpandOperator`, `HdrLimit` (src/color/mod.rs).

Places an SDR source in Rec.2100: linearised, (graded), expanded to nits, limited at `peak_nits`, encoded with `to`'s transfer. `operator` is `{ Linear: { sdr_white_nits } }` (a multiply; nothing above white invented; the one for editing into headroom) or `'Bt2446A'` (ITU-R BT.2446-1, 100 to 1000 cd/m², clips its input at SDR white).

```js
await pixl.convert({
  /* ...the rest of the request: ../convert/index.md#the-whole-request */
  encode: { Png: { compression: 'Balanced', filter: 'Adaptive' } },
  pixel: { depth: 'Sixteen', channels: null },
  color: { Expand: { to: 'Rec2100Pq', operator: { Linear: { sdr_white_nits: 203 } }, peak_nits: 1000, limit: 'Clip' } },
  hdr: null,
})
```

Traps:
- `to` must be `'Rec2100Pq'` or `'Rec2100Hlg'` (`color.to`); into another space use `ConvertTo`.
- `'Bt2446A'` clips at SDR white, so headroom a grade added is lost there. Grade into headroom with `Linear`.
- `hdr` is refused under `Expand`; the sink must be JPEG XL, AVIF or PNG unless `sdr` renders an SDR output ([below](#an-sdr-rendition-beside-an-hdr-master-sdr)).
- An SDR photo whose output should be SDR or HDR by the sink is [Master](master.md)'s job, not `Expand`'s.

## Working on an HDR source: `hdr`

Use: `HdrWorking { reference_white_nits, peak_nits, limit }` (src/color/mod.rs), `ConvertRequest.hdr`.

Under `Preserve` (or an `Assign` to `Rec2100Pq`/`Rec2100Hlg`) on a PQ/HLG source, any float work (a grade, a linear resize, a rotation or transform, a lens correction, a retouch, overlays, output sharpening, an `sdr` rendition, an applied gain map, enhance model steps, a headroom inspection) needs `hdr`: the frame is decoded to nits, divided by `reference_white_nits` (1.0 = that white, highlights above it unclipped), worked on, multiplied back, limited at `peak_nits`, re-encoded. It is refused when none of those is present.

```js
color: 'Preserve',
hdr: { reference_white_nits: 203, peak_nits: 1000, limit: 'Clip' },
grade: { /* see ../grade/index.md */ },
```

Traps:
- `hdr` with no float work is `InvalidRequest` on `hdr`: send `null` for a plain copy.
- `hdr` is refused under `ConvertTo`, `ToneMap`, `Expand` and an SDR `Assign` (except `ToneMap` beside an applied gain map).
- `reference_white_nits` decides what 1.0 means to the grade: 203 is BT.2408's graphics white.

## The limit

Use: `HdrLimit` `'Clip'` | `{ Rolloff: { knee_nits, source_max_nits } }` (src/color/mod.rs).

What the egress does above a peak, beside every `peak_nits` it limits (`hdr.limit`, `Expand.limit`). `'Clip'` clamps per channel in nits. `Rolloff` is BT.2390's Hermite: untouched up to `knee_nits`, exactly the peak at and above `source_max_nits`. The graph's `Expand` node reports how many samples were held to the peak in its `NodeReport.detail`.

Traps:
- A knee too high makes the curve non-monotone and is refused; the error states the largest knee allowed for that peak and source maximum. Read it rather than searching.
- `ToneMap` into `Rec2100*` always clips.

## An SDR rendition beside an HDR master: `sdr`

Use: `SdrRendition { to, operator, mode, source_peak_nits, target_peak_nits, gamut, intent, black_point_compensation, grade }` (src/request.rs).

When the request holds an HDR master (`Preserve` or an HDR `Assign` with `hdr` on a PQ/HLG source, or `Expand`), `sdr` renders the output as SDR at the egress: the master tone mapped from `source_peak_nits` to `target_peak_nits`, then the rendition's own `grade`, then into `to`. It is also what a written gain map's base is ([gain-maps.md](gain-maps.md#writing-a-gain-map-beside-sdr)).

```js
color: 'Preserve',
hdr: { reference_white_nits: 203, peak_nits: 1000, limit: 'Clip' },
sdr: {
  to: 'Srgb', operator: 'Bt2390', mode: 'PerChannel',
  source_peak_nits: 1000, target_peak_nits: 203, gamut: 'Compress',
  intent: 'RelativeColorimetric', black_point_compensation: true,
  grade: null,                 // a look on the SDR output only: ../grade/index.md
},
```

Traps:
- Refused: `sdr.to` an HDR space; `sdr` under `ToneMap`, `ConvertTo` or an SDR `Assign`; with `inspect` or `resampler: 'Ai'`; with no HDR master (an SDR source under `Preserve`).
- `measure` at `Working` measures the master; to measure a written SDR rendition, run `Measure` on a `DecodeFile` of it ([analysis](../analysis/index.md)).
- A region with an `sdr.grade` and a resize is refused (`resize`).

## Light levels and what the sink writes

Use: `SourceInfo.peak_nits` (src/request.rs), `EncodeFile` (src/graph/nodes/pipeline/encode_file.rs).

Every HDR egress measures MaxCLL and MaxFALL on the pixels it wrote and stores them where the sink has a place (JPEG XL `intensity_target`, PNG `cLLI`, HEIF `clli`). The source's own `clli`/`mdcv` never survives a transform, and mastering-display data is never written.

Traps:
- 8-bit PQ/HLG is refused by `pixel.depth` wherever PIXL computes it: use `'Sixteen'` (AVIF `bit_depth` 10 or 12) or floats. An 8-bit PQ file only copied keeps its 8 bits.
- An integer TIFF cannot state PQ/HLG. For an uncompressed HDR proxy use `encode: { Pixels: {...} }`: the `EncodeFile` node's signal states the CICP and the bytes carry the HDR signal.
- Headroom is `log2(MaxCLL / working white)`; probe a black frame's MaxCLL as zero.
- To see where headroom lies, `inspect: { Headroom: { stops } }` outputs a grey plane on any HDR path: [grade](../grade/index.md).
- A RAW edited into headroom is `Scene` (linear PixlRGB, unclamped), a grade, then `Expand` with `Linear` into PQ, or simply `Master` with headroom: [raw](../raw/index.md).
