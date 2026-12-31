# Grading

Up: [SKILL.md](../../SKILL.md). Related: [colour](../colour/index.md), [geometry](../geometry/index.md), [analysis](../analysis/index.md), [convert](../convert/index.md).
Full docs: docs/engine/grading.md. Examples: bindings/node/__test__/masks.test.mjs, inspect.test.mjs, held.test.mjs, gpu.test.mjs; tests/grading.rs, tests/masking.rs, tests/looks.rs.

PIXL runs a whole RAW converter's grade inside `convert`: layers, masks, blend modes, curves, HSL, wheels, LUTs, detail, looks, all in floats with one rounding at the end. Don't touch decoded pixels in JS, don't composite layers yourself, don't build a mask by hand: state the grade and read what ran from the render's node lines (and the written output).

- [ops.md](ops.md): every `GradeOp` in one table, smoothing, Tone's base, LUTs, added colour, masked groups.
- [masks.md](masks.md): `Mask`, components and their algebra, every shape, the edge controls, refine, brush strokes.
- [regions-inspect.md](regions-inspect.md): `region` (a 1:1 tile), inspection planes, pinned measurements for drags.
- [output.md](output.md): overlays (a watermark) and output sharpening.
- [gpu.md](gpu.md): a GPU session, `render`'s `placement`, small edits for drags.

## A grade is layers of stages of ops

Use: `convert` (bindings/node/lib.d.ts), `Grade`, `GradeLayer`, `Blend`, `BlendMode`, `GradeStage`, `GradeSpace`, `GradeOp` (src/color/grade.rs), `GradeReport` (src/color/grade.rs).

`grade: { layers }`. Each layer runs on what the one before produced. A layer is `{ name, enabled, opacity, mask, blend, stages }`; a stage is `{ space, ops }`; ops run in order in the stage's space. The composite is `out = in + w × (blend(in, stages(in)) − in)` with `w = opacity × mask`; `w == 0` leaves the pixel bit-identical.

```js
const pixl = require('@xuckless/pixl-engine')
const identityPrimary = {
  exposure: 0, lift: { r: 0, g: 0, b: 0 }, gamma: { r: 1, g: 1, b: 1 }, gain: { r: 1, g: 1, b: 1 },
  contrast: 1, contrast_pivot: 0.18, saturation: 1, hue_shift: 0,
}
const srgb = { Encoded: { space: 'Srgb', intent: 'RelativeColorimetric', black_point_compensation: false } }
const grade = {
  layers: [{
    name: 'base', enabled: true, opacity: 1, mask: null,
    blend: { mode: 'Normal', space: 'LinearWorking' },
    stages: [
      // Physics in scene-linear light: white balance and exposure.
      { space: 'LinearWorking', ops: [
        { WhiteBalance: { temperature_kelvin: 5600, tint: 0.002 } },
        { Primary: { ...identityPrimary, exposure: 0.3 } },
      ] },
      // The look on display-referred values.
      { space: srgb, ops: [
        { Tone: { highlights: -0.4, shadows: 0.3, whites: 0, blacks: -0.1, smoothing: null, base: null } },
        { Vibrance: { amount: 0.4, skin_protection: 0.8, smoothing: null } },
      ] },
    ],
  }],
}
const { report, objects } = await pixl.convert({ /* ...the rest of the request: ../convert/index.md#the-whole-request */ grade })
// graph lowering: each stage is a GradeOps node (layers through LayerMix with blend/opacity/mask);
// RenderReport.nodes lists them in evaluation order. There is no per-layer report object;
// grade_run's internal GradeReport is not currently copied into NodeReport.detail.
```

Traps:
- An empty layer, a stage with no ops, or a grade with no layers is refused: drop the field (`grade: null`) instead.
- `enabled: false` and `opacity: 0` skip the stages but still plan them: an unreadable `.cube` in a disabled layer is still `Io`. That is on purpose; don't strip disabled layers to dodge an error.
- A mask is evaluated on the layer's input, not its output, so a hue shift never moves its own selection. Don't feed a layer's result back as its mask.
- A grade is refused with `resampler: 'Ai'` and on the bitstream copies (no pixels are decoded there).
- Order is meaning: a LUT after a curve is not a curve after a LUT, and two layers that each add a stop add two.
- Don't round to 8 bits between layers or stages: there is [one rounding](../convert/index.md), at the output depth.

## Grade spaces

Use: `GradeSpace` (src/color/grade.rs), `ColorSpaceRef`, `LogSpace` (bindings/node/types.d.ts).

`'LinearWorking'` is scene-linear PixlRGB, no transform, values above 1 allowed: the place for `WhiteBalance`, exposure, `AddColor` as light. `{ Encoded: { space, intent, black_point_compensation } }` is any `ColorSpaceRef` (`'Srgb'` is the usual one for curves, LUTs and the panels), a log space (`'AcesCct'`, `'DavinciIntermediate'`, `'PixlLog'`) for `LogWheels`, or `'Rec2100Pq'`/`'Rec2100Hlg'` in an HDR pipeline. A blend and a mask name a space the same way.

Traps:
- `WhiteBalance` runs only in `LinearWorking`, `Encoded { LinearSrgb }` or `Encoded { LinearPixlRgb }`; elsewhere it is refused. `GainBalance` is the per-channel Temp/Tint for an encoded stage.
- `Primary.exposure` is stops only in a linear stage; in an encoded one it multiplies code values.
- `Multiply` in `LinearWorking` is not `Multiply` on sRGB code values. To match a compositing app, blend in `Encoded { Srgb }`. `Screen`, `Overlay`, `HardLight`, `SoftLight` are refused in the linear spaces.
- A log space is grading only: refused as `color.to` and `sdr.to`. In a log stage `WhiteBalance`, `ParametricCurve`, a `PaintOverlay` vignette and the display-range blends are refused.
- A PQ/HLG stage outside an HDR pipeline is refused by name. HDR pipelines: [colour](../colour/index.md).
- `types.d.ts`'s `ColorSpaceRef` lists neither `'LinearDisplayP3'` nor the log spaces, which src/color/mod.rs accepts; the log spaces are typed as `LogSpace`.

## Presets are the JSON

Use: `Grade` (src/color/grade.rs); the grade types derive serde, so a grade crosses JSON directly (no separate preset helper functions).

A saved look is `JSON.stringify(grade)`; load it back with `JSON.parse` and put it in the request. Nothing in the engine stores it. The schema of every type is bindings/agent/manifest/engine.schema.json.

Traps:
- Unknown fields are refused by name (`deny_unknown_fields`), so a typo never silently becomes an identity. Migrate old presets field by field (`ParametricCurve.reach`, `Grain.response`/`chroma` and `Tone.base`'s method are required now).
- A `{ Lut: { lut: { Path } } }` is read relative to the process's working directory at every render: store an absolute path, or `{ Cube: text }`.
- Caches, models and GPU sessions are native objects, never JSON: a preset can't hold them. They go beside the request ([objects](../node/objects.md)).
- An op field is bounded only by being finite, so a saved look never turns into a refusal; an overflow is `Invariant` naming the op (`grade.layers[0].stages[1].ops[2]`). Keep the edit and tell the user which adjustment: [errors](../node/index.md).
