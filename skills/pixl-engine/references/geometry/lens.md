# Lens corrections

Up: [index](index.md). Related: [framing](framing.md), [raw](../raw/index.md) (`dngLensCorrection`, a DNG's OpcodeList3), [grade ops](../grade/ops.md) (`Defringe` for longitudinal CA).
Full docs: docs/engine/geometry.md#lens-corrections-srclensrs-srcwarprs, the doc comments in src/lens.rs (every model's formula). Examples: bindings/node/__test__/smoke.test.mjs (`lensFrame`, the `LateralCa` analysis); tests/lens.rs, tests/fringe.rs.

PIXL applies distortion (Lensfun's Poly3, Poly5, PtLens; DNG's rectilinear and fisheye warps; fisheye projections), lateral chromatic aberration, vignetting and a flat-field, in one warp with fold and minification checks, and measures lateral CA from the picture. It has no lens database and decides nothing: the caller states each model with its coefficients for this shot (from Lensfun, an LCP, the DNG).

## The correction

Use: `LensCorrection` (src/lens.rs; `Json` in bindings/node/types.d.ts), `Distortion`, `DistortionModel`, `LensGeometry`, `RadiusUnit`, `LateralCa`, `LateralCaModel`, `ChannelPlanes`, `Vignetting`, `VignettingApply`, `VignettingAt`, `FlatField` (src/lens.rs), `lensFrame`, `LensReport` (bindings/node/lib.d.ts, types.d.ts).

`lens: { distortion, lateral_ca, vignetting, outside, resampler, flat_field }`, each part `null` when not applied. Every model states its `geometry: { centre, unit }`. `lensFrame(lens, w, h, threads)` plans it without pixels: the rectangle `'Crop'` keeps, the pixels left with no picture, the largest shift.

```js
const geometry = { centre: { x: 0.5, y: 0.5 }, unit: 'HalfDiagonal' }
const lens = {
  distortion: { model: { PtLens: { a: 0.003, b: -0.012, c: 0 } }, geometry, amount: 1, scale: 1 },
  lateral_ca: { model: { Scale: { red: 1.0004, blue: 0.9997 } }, geometry, amount: 1, planes: 'Frame' },
  vignetting: { k: [-0.3, 0.1], apply: 'Divide', at: 'Source', geometry, amount: 1 },
  outside: 'Crop',
  resampler: 'Lanczos3',
  flat_field: null,
}
const { report: plan } = await pixl.lensFrame({ lens, width, height, threads: 4, limits: null })
plan.frame         // what Outside 'Crop' keeps, in canvas pixels ("constrain crop")
plan.outside_pixels
```

Traps:
- `outside` and `resampler` are required exactly when `distortion` or `lateral_ca` is stated, and refused otherwise (vignetting alone takes neither).
- `geometry.unit` (`'HalfShorterSide'`, `'HalfDiagonal'`, `'FarthestCorner'`, `{ Focal: { x, y } }`) has no default because sources normalise differently: the DNG opcodes use `FarthestCorner`, an Adobe camera model `Focal`. Take it from your coefficients' source; a wrong unit is a wrong correction, not an error.
- Vignetting `apply` is `'Divide'` or `'Multiply'` because sources disagree; `at: 'Corrected'` for a gain stated after the warp (a DNG `FixVignetteRadial`).
- `lateral_ca.planes: 'Camera'` (Lensfun's TCA is calibrated there) needs a RAW developed with `Develop` or `Scene`; any other source is refused by `lens.lateral_ca.planes`.
- An ICC profile that is not matrix/TRC names no primaries, so lateral CA on it is refused. CA and per-plane warps are refused on grey.
- A fold, a minification past 8×, a vignetting gain at or below 0, or `'Refuse'` with pixels outside is refused at plan time, before decoding.
- `'Transparent'` needs an alpha channel (`pixel.channels`).
- For a DNG, don't transcribe OpcodeList3 yourself: `dngLensCorrection` returns it as this `LensCorrection` ([raw](../raw/index.md)).

## Measuring lateral CA

Use: `ImageAnalysisKind` (src/graph/nodes/pipeline/image_analysis.rs), `LateralCaReport` (bindings/node/types.d.ts), `LateralCaFit` (src/lateral_ca.rs).

The `LateralCa` analysis ([graph](../node/graph.md#an-analysis-of-a-photo)) measures red's and blue's radial shift from green and fits `'Scale'` or `'Poly3'`. Its `lateral_ca` drops straight into `lens.lateral_ca`.

```js
const { report: ca } = await onPhoto({ ...request, lens: null }, { ImageAnalysis: { analysis: { LateralCa: {
  geometry: { centre: { x: 0.5, y: 0.5 }, unit: 'HalfDiagonal' }, model: 'Scale', planes: 'Frame',
} } } })
lens.lateral_ca = ca.lateral_ca // red_before_px → red_after_px says what it fixed
```

Traps:
- Measure the uncorrected picture: `lens: null`, no crop.
- `planes: 'Camera'` needs a developed RAW, whose camera planes ride on its picture. An HDR or grey picture is refused.
- `'Poly3'` is refused with an anisotropic `Focal` unit.
- Longitudinal (purple and green) fringes are not lateral CA: that is the `Defringe` grade op.
