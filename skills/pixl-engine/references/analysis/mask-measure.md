# Measuring a mask

Up: [index](index.md). Related: [measure](measure.md), [ai](../ai/index.md) (where planes come from), [grade](../grade/index.md) (masks), [graph](../node/graph.md).
Full docs: src/graph/nodes/pipeline/mask_measure.rs, src/mask_measure.rs. Example tests: tests/mask_measure.rs, bindings/node/__test__/masks.test.mjs; bindings/agent/engine.js (`measureMask`).

PIXL measures a coverage plane's shape, its agreement with other masks (IoU, boundary F-score) and how its edges sit on a depth map, exactly and identically at any thread count. Don't compute IoU or connected components in JS over a decoded PNG. What counts as a "good" mask is yours.

## The MaskMeasure node

Use: `MaskMeasure`, `DepthEdges` (src/graph/nodes/pipeline/mask_measure.rs), `MaskMeasureReport` (bindings/node/types.d.ts), `MaskRaster` (src/graph/nodes/planes/mask_raster.rs).

A node with ports `mask`, `compare` (any number) and `depth` (optional). Its input is any plane of the graph: a layer's mask, or a PNG through `MaskRaster`. A mask is a plane at its own `threshold` (above 0, at most 1).

```js
const at = (name, kind, inputs = []) => ({ uid: uidOf(name), name, kind, curves: [], inputs })
const png = (name, path) => at(name, { MaskRaster: { raster: { source: { Png: path }, resampler: 'Nearest' } } }, [{ port: 'frame', from: uidOf('frame') }])
const { graph } = (await pixl.graph({ graph: {
  nodes: [
    at('frame', { Solid: { rect: { x: 0, y: 0, width, height }, rgb: [0, 0, 0], alpha: 1, colour: { headroom_nits: null, referred: 'Display', unbounded: false } } }),
    png('mine', minePath), png('other', otherPath),
    at('measure', { MaskMeasure: { threshold: 0.5, compare: [0.5], boundary_tolerance: 2, depth: null } },
      [{ port: 'mask', from: uidOf('mine') }, { port: 'compare', from: uidOf('other') }]),
  ],
  outputs: [{ name: 'measure', from: uidOf('measure') }],
} })).objects
const { report } = await pixl.render({ ...RENDER, outputs: ['measure'] }, { graph })
report.outputs.measure.report // shape.pixels, shape.components, compare[0].iou, compare[0].boundary_f
```

Traps:
- Every plane must lie on one rectangle, or the node refuses it by `inputs`. `MaskRaster` brings a picture to its `frame`'s.
- `compare` holds one threshold per connected plane; `depth` is stated exactly when its port is connected.
- IoU and boundary F are `null` where there is nothing to divide by (two empty masks); handle it.
- Depth is relative, never normalised: compare the reported medians and ratios, not absolute values.
