# Measuring pixels

Up: [index](index.md). Related: [mask-measure](mask-measure.md), [convert](../convert/index.md), [colour](../colour/index.md) (HDR), [geometry](../geometry/index.md) (`lens`, orientation).
Full docs: docs/engine/surface.md (Measurements and analyses on the graph), docs/engine/graph.md (pipeline nodes), src/analyze.rs, src/analyze/scopes.rs. Example tests: tests/analyze.rs, tests/measure.rs, tests/scopes.rs, bindings/node/__test__/smoke.test.mjs.

PIXL reads the pixels once and returns the numbers an "Auto" button, a histogram panel or a scope is made from: histograms, percentiles, clipping, means and grey-world gains, saturation and hue, noise, waveform, vectorscope and chromaticity grids. Don't decode the picture in JS to count pixels; ask for the numbers. What to do with them is yours.

The `analyze` call is gone: `Measure` is a graph node (`src/analyze.rs`) that returns `ImageStats` as a `Value::Measurement`. The deleted `focus`, `phash` and `weights` measures have no graph node (docs/engine/graph.md "Not yet").

## Measure

Use: `Measure`, `ImageStats`, `ScopeSpec`, `AnalysisDomain`, `TransparentPixels`, `MeasureAt` (src/analyze.rs), `HdrSignal` (src/color/mod.rs).

Every knob is stated. `at: 'Working'` goes with `domain: 'Linear'` (the working image, linear PixlRGB); `at: 'Output'` with `domain: 'Encoded'` (the values a sink would write, what a histogram panel shows), and then the node's `signal` states the encoding, as an `EncodeFile`'s does. `stride` skips pixels, never resamples. `transparent` is `'Include'` or `'Exclude'` (alpha-0 pixels).

```js
// onPhoto: ../node/graph.md#an-analysis-of-a-photo
const { report: stats } = await onPhoto(request, { Measure: { measure: {
  at: 'Working', domain: 'Linear', bins: 256, percentiles: [1, 50, 99], clip_low: 0, clip_high: 1,
  hue_bins: 12, stride: 4, transparent: 'Include', noise: true, scopes: null,
} } })
// ImageStats: luma_histogram, channel_mean, …
```

Traps:
- A PQ/HLG source in `Linear` needs `hdr: { reference_white_nits, peak_nits }` on the old request path; the graph `Measure` reads a graph image's own `ColourState` headroom. `gain_map: { Apply }` enters as the HDR rendition. See [colour](../colour/index.md).
- `grey_world_gain` is reported, never applied; `null` for a zero-mean channel. Turn it into a white balance with [whiteBalanceFromPixel](index.md#whitebalancefrompixel-the-eyedropper).
- Every measure reads the same `domain`: compute over one frame on one domain when comparing.

## Measure inside convert

Use: `Measure`, `ImageStats` (src/analyze.rs), `ConvertGraphReport` (src/graph/lower/convert.rs), `RenderReport` (src/graph/render.rs).

`measure` on a `ConvertRequest` lowers to a `Measure` node and returns its `ImageStats` as the **`measure` output** of `RenderReport.outputs` (`Value::Measurement`); it is not a `ConvertReport.stats` field any more. `at: Output` measures the values handed to the encoder in the conversion's own signal; `at: Working` the light before it.

```rust
let r = convert(ConvertRequest { /* ...the rest of the request: ../convert/index.md#the-whole-request */ measure: Some(Measure { at: MeasureAt::Working, domain: AnalysisDomain::Linear, /* ... */ }) })?;
let stats: &ImageStats = match &r.render.outputs.iter().find(|(name, _)| name == "measure").unwrap().1 {
    pixl_engine::graph::Value::Measurement(m) => m.downcast_ref::<ImageStats>().unwrap(),
    _ => unreachable!(),
};
```

Traps:
- Refused on the bitstream copies and RAW to DNG (they never decode), and `at: Working` on a run with no float pass (`measure.at`).

## Scopes

Use: `ScopeSpec`, `ScopeReport` (bindings/node/types.d.ts).

`scopes: { waveform, vectorscope, chromaticity }` on `Measure`, each `null` or its grid, at least one named. Grids come back row-major with **row 0 at the bottom** of the vertical axis (`Float64Array`s in the Node binding). Waveform: `counts[level * columns + column]`, `planes` `'Luma' | 'Channels' | 'LumaAndChannels'` (channels side by side are a parade). Vectorscope: `counts[crRow * size + cbColumn]` over `±extent`, `matrix` `'Bt601' | 'Bt709' | 'Bt2020Ncl'`. Chromaticity: u′v′ over 0–0.65, `domain: 'Linear'` only.

```js
const scopes = {
  waveform: { columns: 256, levels: 128, planes: 'LumaAndChannels' },
  vectorscope: { size: 128, matrix: 'Bt709', extent: 0.5 },
  chromaticity: null,
}
// in Node, stats.scopes.waveform.luma: Float64Array(256 * 128); flip rows when drawing top-down.
// in Rust, WaveformReport holds the same row-major counts.
```

Traps:
- `columns` must be at most the sampled frame's width (`ceil(width / stride)`; in `convert`, the output's width after `resize`), else `scopes.waveform.columns`, checked before any pixel is read. `columns × levels ≤ 2²⁴`.
- Memory is `planes × levels × columns × 8` bytes for a waveform (512 MiB at the cap with `LumaAndChannels`): keep grids at display size.
- Values past the vectorscope's `extent` or the chromaticity span count in `outside`, never on the border; black counts in the chromaticity's `undefined`.
- `matrix: 'Identity'` is refused for the vectorscope.
