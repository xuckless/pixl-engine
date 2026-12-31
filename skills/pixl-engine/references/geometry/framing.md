# Framing and upright

Up: [index](index.md). Related: [lens](lens.md), [regions](../grade/regions-inspect.md), [grade ops](../grade/ops.md) (`Vignette` after a crop).
Full docs: docs/engine/geometry.md#framing-and-regions, docs/engine/geometry.md#upright-srcuprightrs-srclinesrs, the doc comments on `Framing` and `Transform` in src/framing.rs. Examples: bindings/node/__test__/smoke.test.mjs; tests/framing.rs, tests/transform.rs, tests/upright.rs.

PIXL applies the eight EXIF orientations exactly, straightens, corrects perspective and crops in one resample, finds the largest clean crop, and finds straight lines to suggest an Upright. Don't compute a rotated crop's rectangle or detect lines yourself.

## Orientation, straighten, crop

Use: `Framing`, `Orientation`, `CropRect`, `Outside`, `FramingReport` (src/framing.rs), `framingCrop`, `MaskBounds` (bindings/node/lib.d.ts, types.d.ts).

`framing: { orientation, rotate_degrees, rotate_resampler, crop, transform, outside }`. `rotate_degrees` is `-45..=45`, clockwise positive. `crop` is `{ x, y, width, height }` as fractions of the straightened canvas. `outside` says what happens to corners with no picture: `'Crop'` (the largest clean rectangle inside `crop`, at its aspect), `'Transparent'` (needs an alpha channel), `'Refuse'`.

```js
// EXIF Orientation values to Orientation names (SourceInfo.orientation, 0 is none).
const ORIENTATION = { 0: 'Normal', 1: 'Normal', 2: 'FlipHorizontal', 3: 'Rotate180', 4: 'FlipVertical',
  5: 'Transpose', 6: 'Rotate90', 7: 'Transverse', 8: 'Rotate270' }
const framing = {
  orientation: ORIENTATION[info.orientation],
  rotate_degrees: 2.5, rotate_resampler: 'Lanczos3',
  crop: { x: 0.1, y: 0.1, width: 0.8, height: 0.8 },
  transform: null,
  outside: 'Crop',
}
// What will be kept, in pixels of the frame, before rendering (pure, synchronous):
const { report: kept } = pixl.callSync('framing_crop', { framing, width, height }) // { x, y, width, height }
// The render crops to the same rectangle, and the EXIF orientation written becomes 1.
```

Traps:
- `outside` is required exactly when the framing rotates or has a `transform` (an identity one too), and refused otherwise: a crop-only framing has `outside: null`. A rotation under `'Refuse'` needs a `crop` clear of the corners.
- `framingCrop`'s `width`/`height` are the frame framing receives (oriented and lens-corrected; `extent` on the graph's node says its size), not the file's stored size.
- With no rotation and no transform nothing is resampled; the crop is exact. Don't add a 0.01° rotation "to be safe".
- With `framing` present the output's EXIF Orientation is rewritten to 1; without it the tag is copied. Never apply both the tag and your own turn.
- A minification past 8× (an extreme keystone) is refused by `framing.transform`.

## Perspective: Upright

Use: `uprightFromLines` (bindings/node/lib.d.ts), `UprightReport`, `Transform`, `GuideLine` (bindings/node/types.d.ts), `UprightMode` (src/upright.rs).

The `Upright` analysis ([graph](../node/graph.md#an-analysis-of-a-photo)) finds the picture's lines and answers a `Transform` for `'Level'` (roll), `'Vertical'` (pitch and roll) or `'Full'`. `uprightFromLines({ lines, width, height, focal })` is the guided version from lines the user drew (fractions of the frame). Neither applies anything: put the answer in `framing.transform`.

```js
const { report } = await onPhoto(request, { ImageAnalysis: { analysis: { Upright: { mode: 'Vertical', focal: 28 / 43.27 } } } })
const framed = { ...framing, transform: report.transform, outside: 'Crop' }
// Guided: two converging verticals.
const { report: t } = pixl.callSync('upright_from_lines', { width, height, focal: 1, lines: [
  { from: { x: 0.3, y: 0.1 }, to: { x: 0.28, y: 0.9 } },
  { from: { x: 0.7, y: 0.1 }, to: { x: 0.72, y: 0.9 } },
] })
```

Traps:
- `focal` is the 35 mm-equivalent focal length over 43.27 mm (a fraction of the diagonal, `0.05..=20`), not millimetres. It must match between the suggestion and the `Transform` you keep.
- A mode the lines cannot support is refused (`Unsupported`, naming what was found), never answered with less: fall back to `'Level'` yourself if you want to.
- `uprightFromLines` refuses one line of a kind beside two of the other, and an empty list, by `lines`.
- Ask with the `orientation`, `raw` and `lens` the `convert` will use and no other framing, or the lines are found in another frame. An HDR picture is refused.
