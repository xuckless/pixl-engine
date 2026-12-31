# Retouch

Up: [index](index.md). Related: [masks](../grade/masks.md) (`Feather`, `Refine`), [ai](../ai/index.md) (the inpainting model behind `Remove`, `faces` for eye positions), [regions](../grade/regions-inspect.md).
Full docs: docs/engine/geometry.md#retouch-srcretouch, the doc comments in src/retouch/mod.rs. Examples: bindings/node/__test__/smoke.test.mjs (the `HealSource` analysis), bindings/agent/tools/edit.js (the agent's retouch steps); tests/retouch.rs, tests/ai_remove.rs.

PIXL clones, heals (a multigrid Poisson solve), fills (seeded PatchMatch), removes with an inpainting model, and fixes red and pet eyes, all placed by the caller and exact in a region. It also suggests where a heal should copy from. Don't patch pixels in JS or run an inpainter yourself.

## Steps

Use: `Retouch`, `RetouchStep`, `Spot`, `SpotShape`, `ContentFill`, `AiRemove`, `RedEye`, `PetEye`, `Ellipse`, `Catchlight`, `RetouchReport` (src/retouch/mod.rs), `InpainterRef` (src/ai/inpaint.rs).

`retouch: { space, steps }`, steps in order, each on what the one before produced: `{ Clone: Spot }`, `{ Heal: Spot }`, `{ Fill: ContentFill }`, `{ Remove: AiRemove }`, `{ RedEye: { pupils, feather, refine, desaturate, darken } }`, `{ PetEye: { pupils, feather, refine, amount, pupil_level, catchlights } }`. A spot's shape is `{ Circle: { centre, radius } }` or `{ Stroke: { points, radius } }`.

```js
const spot = (centre, radius) => ({ Circle: { centre, radius } })
const retouch = {
  space: { Encoded: { space: 'Srgb', intent: 'RelativeColorimetric', black_point_compensation: false } },
  steps: [
    { Heal: { shape: spot({ x: 0.42, y: 0.31 }, 0.01), source_offset: { x: 0.03, y: 0 },
              feather: { radius: 0.004, edge: 'Zero' }, refine: null, opacity: 1 } },
    { Fill: { shape: { Stroke: { points: [{ x: 0.1, y: 0.8 }, { x: 0.3, y: 0.78 }], radius: 0.006 } },
              feather: { radius: 0.003, edge: 'Zero' }, refine: null, opacity: 1, patch: 7, iterations: 10, seed: 1 } },
  ],
}
const { report, objects } = await pixl.convert({ /* ...the rest of the request: ../convert/index.md#the-whole-request */ retouch })
// report.render.nodes: the Retouch node's detail line says what each step did
```

Traps:
- Positions are fractions of the oriented, lens-corrected frame; radii and feathers fractions of its shorter side. `source_offset` is fractions of the width and height (`-1..=1`), rounded to whole pixels, and the moved spot (plus a ring for a heal) must lie inside the frame, or it is refused by `retouch.steps[i].source_offset`.
- `space` is where blends, the heal's solve and the eye maths run; a PQ/HLG space needs an HDR pipeline.
- `Fill`'s `patch` is odd, `3..=15`; `iterations` `1..=50`; the same `seed` on the same frame is the same fill. A fill or a remove makes pixels that were never in the photo: say so to your user.
- `Remove` needs an `enhance` build (`NotImplemented` otherwise, after its fields are checked) and a full `InpainterRef` in `model`; `context` (`0..=4`) is how much surrounding the model sees. It is refused on an HDR pipeline with headroom. Build the ref from [ai](../ai/index.md).
- A `refine` that selects nothing makes the step an identity reported with `pixels: 0`. Offer a plain heal (`refine: null`) when you read that; PIXL never swaps one in.
- Red eye is refused on a grey picture; place `pupils` yourself (from `faces` landmarks, say). PIXL finds no eyes.
- 1 to 1024 steps; an empty list is refused: use `retouch: null`.

## Where to copy from

Use: `ImageAnalysisKind` (src/graph/nodes/pipeline/image_analysis.rs), `HealSourceReport` (bindings/node/types.d.ts), `HealSourceScore` (src/retouch/suggest.rs).

The `HealSource` analysis ([graph](../node/graph.md#an-analysis-of-a-photo)) scores candidate offsets around a spot on the ring of pixels around it and answers the best as a `source_offset`. `'Texture'` (means taken off) for a heal, `'Difference'` for a clone. Pure advice.

```js
const { report: best } = await onPhoto({ ...request, retouch: null, grade: null }, { ImageAnalysis: { analysis: { HealSource: {
  shape: { Circle: { centre: { x: 0.42, y: 0.31 }, radius: 0.01 } },
  feather: { radius: 0.004, edge: 'Extend' }, refine: null, score: 'Texture',
} } } })
retouch.steps[0].Heal.source_offset = best.source_offset
```

Traps:
- Ask with the `orientation`, `raw` and `lens` the `convert` uses, and the `feather` and `refine` of the step, or the ring is not the step's.
- It reads the picture you give it: leave the grade out, or the ring is scored on graded pixels the retouch never sees.
