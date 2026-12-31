# Masks

Up: [index](index.md). Related: [ops](ops.md), [regions and inspection](regions-inspect.md), [ai](../ai/index.md) (segment, prompt and face masks), [analysis](../analysis/index.md) (`measureMask`, `regionReach`).
Full docs: docs/engine/grading.md#masks. Examples: bindings/node/__test__/masks.test.mjs; tests/masking.rs, tests/held_refine.rs, tests/raster_formats.rs.

PIXL has the polygon fill, feather, gradients, colour-range keys, depth bands, brush strokes, edge snapping and matting, all resolution-free and the same at any thread count. Don't rasterise a mask in JS or send a hand-made bitmap where a shape would do.

## A mask is components combined in order

Use: `Mask`, `MaskComponent`, `MaskMode`, `MaskShape`, `Feather`, `FeatherEdge`, `MaskEdge` (src/color/mask.rs), `MaskReport` (src/color/mask.rs).

`mask: { components, edge, invert, space }` sits on a `GradeLayer` or a `{ Masked: { mask, opacity, ops } }` op. Each component is `{ shape, mode, opacity, invert, feather, refine, smooth, contrast, shift }`, run as shape, smooth, feather, refine, contrast, shift, invert, opacity, then combined: `'Add'` (union), `'Subtract'` (eraser), `'Intersect'`. `edge` runs the same edge controls once more on the whole mask after the algebra.

```js
const component = (shape, mode = 'Add') => ({
  shape, mode, opacity: 1, invert: false,
  feather: { radius: 0.01, edge: 'Zero' }, refine: null, smooth: 0, contrast: 0, shift: 0,
})
const sky = { Polygon: { fill_rule: 'NonZero', contours: [{ points: [
  { x: 0, y: 0 }, { x: 1, y: 0 }, { x: 1, y: 0.45 }, { x: 0, y: 0.5 },
] }] } }
const blue = { Range: { hue: { centre: 220, width: 60, softness: 20 }, saturation: null, luma: null, blur_radius: 3, invert: false } }
const mask = {
  components: [component(sky), component(blue, 'Intersect')],
  edge: null, invert: false,
  space: { Encoded: { space: 'Srgb', intent: 'RelativeColorimetric', black_point_compensation: false } },
}
const layer = { name: 'sky', enabled: true, opacity: 0.8, mask,
  blend: { mode: 'Normal', space: 'LinearWorking' }, stages: [/* ... */] }
// report.render.nodes: the layer's node says what ran; for coverage and bounds, measure the mask (../analysis/mask-measure.md)
```

Traps:
- Coordinates are fractions of the frame (the oriented, lens-corrected one: [geometry](../geometry/index.md)), radii and feathers fractions of its shorter side. Never pixels: the same mask must select the same thing on a proxy and on the export.
- Polygon points outside `0..=1` are refused: clip the shape first. Gradient points may run `-1..=2`.
- One exception to fractions: `HslKey.blur_radius` (in `Range` and `Qualifier`) is whole pixels, at most half the frame's shorter side. Scale it with the frame you render.
- The first component must be `'Add'`; the plane starts empty.
- `space` is required exactly when a component reads pixels (`Range`, `Edges`, any refine) and refused otherwise. A `Masked` group's mask with no space inherits its stage's.
- `smooth`, `contrast`, `shift` are required; `0` is their identity.

## Shapes

Use: `Polygon`, `Contour`, `FillRule`, `HslKey`, `KeyBand`, `RasterMask`, `RasterRef`, `EdgeKey`, `LinearGradient`, `RadialGradient`, `BidirectionalGradient`, `Ramp`, `DepthRange`, `DepthQuantity`, `BrushStrokes` (src/color/mask.rs; `RasterRef`, `BrushStrokes` in bindings/node/types.d.ts).

| Shape | JSON | Notes |
|---|---|---|
| Polygon | `{ Polygon: { contours: [{ points }], fill_rule } }` | `'NonZero'` or `'EvenOdd'`, holes across contours |
| Colour range | `{ Range: HslKey }` | hue in degrees, sat and luma `0..=1`, each band `{ centre, width, softness }` or null |
| Raster | `{ Raster: { source: RasterRef, resampler } }` | 8 or 16-bit grey at the frame's aspect; `segment` planes go here |
| Edges | `{ Edges: { sigma, low, high } }` | luminance step heights |
| Linear gradient | `{ LinearGradient: { from, to, ramp } }` | `ramp` `'Linear'` or `'Smoothstep'` |
| Radial gradient | `{ RadialGradient: { centre, radii: { x, y }, rotation, feather, ramp } }` | radii of the shorter side |
| Two-sided gradient | `{ BidirectionalGradient: { from, centre, to, ramp } }` | full on the centre line |
| Depth band | `{ DepthRange: { depth: { Raster: RasterRef }, quantity, near, far, softness, resampler } }` | `'Depth'` needs `near ≤ far`, `'Disparity'` `near ≥ far` |
| Brush | `{ Strokes: { strokes: [{ dabs: [{ x, y, radius, pressure }], softness, flow }] } }` | flow per stroke, strokes screen; an eraser is a `Subtract` component |

Traps:
- Pass a raster by path (`{ Png: '/abs/mask.png' }`, `{ Tiff }`, `{ Jxl }`). A `PngBytes` array crosses as JSON numbers: a 24 MP plane is about 100 MB of text.
- The `RasterRef` key names the format and is never sniffed: a TIFF under `Png` is refused by `….source.Png`. Float samples, multi-page TIFFs and RAW containers are refused.
- A `segment` or `segmentPrompt` plane is a 16-bit PNG `Buffer`: write it to a file and use `{ Raster: { source: { Png: path }, resampler: 'Bilinear' } }` (`'Nearest'` keeps it hard). Making the plane: [ai](../ai/index.md).
- A brush stroke set too dense (over 100 000 dabs, or segments covering more than 256 frames) is refused by `….Strokes.strokes`: send it as a raster.

## Refine and the edge controls

Use: `Refine`, `GuidedRefine`, `RefineGuide`, `EdgeSnap`, `BilateralSolver`, `Matting` (src/color/mask.rs).

`refine` snaps a rough plane (a proxy-size model mask, a lasso) to the picture's edges: `{ Guided: { radius, epsilon, guide: 'Luma' | 'Colour' } }` (soft, local, cheap), `{ EdgeSnap: { distance } }` (hard), `{ BilateralSolver: { sigma_spatial, sigma_luma, sigma_chroma, lambda, iterations } }`, `{ Matting: { band, epsilon, iterations } }` (soft hair edges). `smooth` (up to 0.05) takes stairs out, `contrast` (0–1) hardens, `shift` (±0.05, positive outward) grows or shrinks.

```js
const subject = component({ Raster: { source: { Png: planePath }, resampler: 'Bilinear' } })
subject.refine = { Matting: { band: 0.005, epsilon: 1e-7, iterations: 100 } }
```

Traps:
- `EdgeSnap`, `BilateralSolver` and `Matting` read the whole frame, so a tile costs a whole frame's refine. Drag with `Guided` (or none) and put the others on at release, or [pin their planes](regions-inspect.md#pinned-measurements-for-drags).

## Raster planes in a drag

Use: `cache` (bindings/node/lib.d.ts), `MaskRaster` (src/graph/nodes/planes/mask_raster.rs).

A `Raster` mask is decoded and resampled at every render that has no cache. Attach a `cache` to `render` and the plane is made once for a frame size; there is nothing to prepare by hand.

Traps:
- Rewriting a file under the same path does not tell the cache: write a new file for a new mask.
