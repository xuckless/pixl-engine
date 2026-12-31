# Overlays and output sharpening

Up: [index](index.md). Related: [ops](ops.md) (`Sharpen`), [masks](masks.md) (`RasterRef`), [convert](../convert/index.md) (resize).
Full docs: docs/engine/grading.md#overlays, docs/engine/grading.md#output-sharpening. Examples: tests/overlay.rs, tests/output_sharpen.rs.

Both run after framing and the resize, before the egress, in floats, rounded once with everything else. Don't composite a watermark onto the encoded output or sharpen it afterwards in another library.

## Overlays: a watermark or a logo

Use: `Overlay`, `OverlayRect` (src/color/overlay.rs), `RasterRef`, `Blend` (bindings/node/types.d.ts, src/color/grade.rs).

`overlays: [{ source, rect: { x, y, width }, opacity, blend, resampler }]`, composited in order onto the output. `rect` is fractions of the output; the height follows the picture's aspect. It is never graded and never resampled with the photo.

```js
const request = { /* ...the rest of the request: ../convert/index.md#the-whole-request */
  resize: { Scale: { factor: 0.5 } },
  overlays: [{
    source: { Png: '/abs/path/logo.png' },
    rect: { x: 0.78, y: 0.8, width: 0.18 }, // the height follows the logo's aspect; it must stay inside
    opacity: 0.8,
    blend: { mode: 'Normal', space: 'LinearWorking' },
    resampler: 'Lanczos3',
  }],
}
// graph lowering: Still -> Transform3 -> Place -> Composite in output pixels; the nodes are in RenderReport.nodes.
```

Traps:
- Resampling is always in linear light in the graph; there is no field for it.
- Refused with `inspect`, a `region`, `resampler: 'Ai'`, the bitstream copies, RAW to DNG, and as an empty list (use `null`).
- The rectangle must lie inside the output. A PQ/HLG overlay is refused, and a colour overlay on a grey output.

## Output sharpening

Use: `OutputSharpen`, `Sharpen` (src/color/grade.rs).

`output_sharpen: { space, sharpen }` sharpens the resized picture for its size (screen, print); `sharpen.radius` is in output pixels. A grade's `Sharpen` is softened away by a downscale; this one is not.

```js
const output_sharpen = {
  space: { Encoded: { space: 'Srgb', intent: 'RelativeColorimetric', black_point_compensation: false } },
  sharpen: { amount: 0.6, radius: 0.8, detail: 0.25, masking: 0.3 },
}
// graph lowering: a GradeOps node with one Sharpen after Resample, before overlays.
```

Traps:
- Same refusals as an overlay: `region`, `inspect`, `resampler: 'Ai'`, the copies and RAW to DNG.
- `amount: 0` sharpens nothing but still forces the float pass; use `null` for none.
- Screen, matte and glossy presets are yours: PIXL takes the four numbers.
