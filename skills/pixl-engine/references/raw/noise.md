# A RAW's noise

Up: [index](index.md). Related: [develop](develop.md), [ai](../ai/index.md), [grade](../grade/index.md) (the wavelet `Denoise`), [node](../node/index.md).
Full docs: docs/engine/raw.md (The mosaic denoiser, The learned demosaic: `DemosaicModel.noise`, the noise read by itself). Example tests: tests/raw_demosaic_noise.rs, tests/mosaic_denoise.rs.

PIXL measures a mosaic's noise (`variance = k * x + sigma2` per plane) from its flat tiles, reads a DNG's NoiseProfile, or takes the numbers you state, and feeds them to a RAW denoiser or to a learned demosaic. It keeps no table of cameras' noise: a host that wants one fills it from the `RawNoise` node. Don't estimate noise in JS.

## Which reading

Use: `MosaicNoise` `{ Stated: { k, sigma2 } }` | `'DngNoiseProfile'` | `'Measured'` | `'MeasuredFloor'` | `'MeasuredGreenFloor'` (src/raw/mosaic_denoise.rs).

- `'Measured'`: a line through each plane's flat tiles; `sigma2` held at 0 where the line puts it below.
- `'MeasuredFloor'`: the same tiles and the same `k` to the bit, with `sigma2` also read near black and never lower. Better for PIXL's own demosaic and for PMRID from about ISO 3200; slightly worse for PMRID at ISO 1600 and under.
- `'MeasuredGreenFloor'`: `MeasuredFloor` from green alone, its line told to every plane; it reads a frame with little flat red or blue that the other two refuse. What `pixl-demosaic-v1-*` state.
- `'DngNoiseProfile'`: the file's own pair per colour.
- `{ Stated }`: one pair for every plane, in sensor units before white balance.

Traps:
- A measured reading reads the whole area, never the region or a band, so a region's develop is told the whole frame's noise.
- `'DngNoiseProfile'` on a file with none, a frame whose noise cannot be read, and a filter that is neither Bayer nor X-Trans are refused by the field that holds the reading (`raw.mosaic_denoise.noise`, `raw.demosaic.noise.noise`).
- On X-Trans every measured reading reads green alone; red and blue are told green's line.

## Reading the noise by itself

Use: `RawNoise` (src/graph/nodes/pipeline/raw_noise.rs), `RawNoiseRequest`, `RawNoiseReport`, `MosaicPlaneNoise` (bindings/node/types.d.ts), `RawPlaneReading` (src/raw_noise.rs).

Opens the RAW as a develop does, reads the area a `Scene` develop with the same `crop` and `dng_opcodes` reads, and returns each plane's `k`, `sigma2` and fit, to the bit what that develop's `noise_planes` would be. A plane with no line carries `unread` (why) instead of refusing the call.

```js
const { graph } = (await pixl.graph({ graph: { nodes: [{ uid: NOISE_UID, name: 'noise', curves: [], inputs: [], kind: { RawNoise: { request: {
  source: { Path: '/photos/IMG_0042.CR2' },
  crop: 'Best',
  dng_opcodes: { list1: 'Apply', list2: 'Apply' },
  noise: 'MeasuredGreenFloor',
  threads: 8,
  limits: null,
} } } }], outputs: [{ name: 'noise', from: NOISE_UID }] } })).objects
const reading = (await pixl.render({ ...RENDER, outputs: ['noise'] }, { graph }, { signal })).report.outputs.noise.report
// reading.cfa, reading.area, reading.noise_from,
// reading.planes: [{ plane: 'Gr', noise: { plane, k, sigma2, fit }, unread: null }, ...]
```

Traps:
- `noise: { Stated }` is refused by `noise` (it is not read from the frame), as is `'DngNoiseProfile'` on a file with none.
- It runs no mosaic denoiser: a develop with one reads what the denoiser left.
- Keep readings by camera and ISO if you like; the engine never does.

## Telling a model the noise

Use: `DemosaicNoise` `'None'` | `{ Map: { noise: MosaicNoise } }` (src/raw/demosaic_model.rs), `DemosaicModelReport.noise_from`, `noise_planes`.

A learned demosaic that takes a noise map (PIXL's own) gets `{ Map: { noise } }` in its ref; demosaicnet takes `'None'`. Stating a reported line back tells the model the same noise to the bit; under `'MeasuredGreenFloor'` every plane holds one line, so one stated pair is the whole reading.

```js
const g = reading.planes.find(p => p.plane === 'Gr').noise
const demosaic = models.ref('pixl-demosaic-v1-bayer', host)   // develop.md, ../ai/index.md
demosaic.noise = { Map: { noise: { Stated: { k: g.k, sigma2: g.sigma2 } } } }
raw.Scene.demosaic = { Model: demosaic }
```

Traps:
- `Map` with `encoding: 'Demosaicnet'` is refused by `raw.demosaic.noise` (demosaicnet takes no noise input), and a graph whose metadata states another noise input is refused when the model loads.
- Stated numbers out of range are refused by `raw.demosaic.noise.noise.k` / `.sigma2`.

## The mosaic denoiser

Use: `MosaicDenoise { model, noise }` (src/raw/mosaic_denoise.rs), `RawDenoiserRef` (src/raw/mosaic_denoise.rs), `ref` (bindings/models/index.d.ts), `MosaicDenoise` node (src/graph/nodes/pipeline/mosaic_denoise.rs).

`mosaic_denoise` runs PMRID on a Bayer mosaic after scaling and before white balance, through the k-Sigma transform with the frame's noise; Scene's wavelet `denoise` can still run after the demosaic.

```js
raw.Scene.mosaic_denoise = { model: models.ref('pmrid', host), noise: 'Measured' }
```

Traps:
- Leave it `null` beside `pixl-demosaic-v1-*`: that model denoises itself.
- It is a model: the `enhance` feature, the runtime and a loaded model work as for every model ([ai](../ai/index.md)).
- `'DngNoiseProfile'` after a mosaic denoiser states the sensor's noise, not what the denoiser left: pairing them is your call.
