# Regions, inspection planes, pinned measurements

Up: [index](index.md). Related: [masks](masks.md), [GPU](gpu.md), [graph](../node/graph.md), [geometry](../geometry/index.md), [colour](../colour/index.md) (the `Headroom` plane).
Full docs: docs/engine/geometry.md#framing-and-regions, docs/engine/graph.md. Examples: bindings/node/__test__/inspect.test.mjs, held.test.mjs; tests/inspect.rs, tests/held.rs.

A 1:1 tile, a mask overlay, a qualifier's key, a gamut warning and a drag that keeps Dehaze steady are all one render each. Don't crop the full render in JS, don't recompute a mask to draw it, don't cache measurements yourself.

## A region is the full render, cut

Use: `Region` (src/framing.rs), `render` (bindings/node/lib.d.ts).

`region: { x, y, width, height, margin: 0 }` on a `convert`, or `roi` on a `render`, renders that rectangle: in pixels of the oriented, lens-corrected frame, or of the framed output when `framing` straightens, transforms or crops. It is the full render cut, byte for byte. Every node says how far it reads, so there is no margin to work out.

```js
const tile = await pixl.convert({ /* ...the rest of the request: ../convert/index.md#the-whole-request */
  grade, region: { x: 2000, y: 1500, width: 512, height: 512, margin: 0 } })
```

Traps:
- `region.margin` other than 0 is refused.
- An op that measures what it sees (Dehaze, Denoise, a whole-frame refine) reads the whole frame for a tile. That is exact and slow: pin its measurement in a cache ([below](#pinned-measurements-for-drags)).
- `output_sharpen`, `overlays` and `resampler: 'Ai'` are refused with a region; a region outside the frame is refused by `region`.

## Inspection planes

Use: `Inspect`, `MaskProbe`, `ColorSpaceRef` (bindings/node/types.d.ts).

`inspect` outputs one grey plane instead of the picture, framed, cut and resized like it: `{ LayerMask: { layer } }`, `{ GroupMask: { layer, group } }` (the n-th `Masked` op), `{ QualifierKey: { layer, qualifier } }`, `{ GamutWarning: { to, intent, black_point_compensation, scale } }` (soft proofing: ΔE2000 / `scale`). `{ Beside: { mask, depth } }` renders the picture unchanged and returns the plane as a second output of the same render, in floats (`depth` is `'F32'`; another is refused by `inspect.depth`).

```js
// The picture and its sky mask in one render, for an overlay drawn by the host.
const r = await pixl.convert({ /* ...the rest of the request: ../convert/index.md#the-whole-request */
  grade, inspect: { Beside: { mask: { LayerMask: { layer: 1 } }, depth: 'F32' } } })
r.objects.file            // the picture, byte for byte the render with inspect: null
r.report.render.outputs   // names the plane and the object that holds its samples
// A plane alone, as a PNG file:
await pixl.convert({ /* ... */ grade, inspect: { LayerMask: { layer: 1 } },
  metadata: { exif: false, icc: false, xmp: false, iptc: false }, dither: 'None',
  encode: { Png: { compression: 'Fast', filter: 'NoFilter' } } })
```

Traps:
- A plane on its own needs `metadata` all false, `dither: 'None'`, a one-channel sink (PNG, TIFF, JPEG, JPEG XL; WebP and AVIF are refused) and `pixel.channels` null or 1. `Beside` keeps the normal render's rules instead.
- `layer`, `group` and `qualifier` count from 0; a group or qualifier is counted stage by stage in the layer. Past the count, no grade, or a layer without a mask is refused by `inspect…`.
- `GamutWarning` is SDR only: refused on an HDR render and for a PQ/HLG `to`.
- `{ Headroom }`: [colour](../colour/index.md).
- A masked layer that is inspected runs over the whole frame instead of its mask's crop: expect a slower render than the plain one.

## Pinned measurements for drags

Use: `render` (`keep`), `cachePin`, `cacheUnpin` (bindings/node/lib.d.ts).

`Dehaze` and `Denoise` measure the picture they see. In a drag you may want them steady while ops before them move. Render the node once with its output in `keep`, pin the kept value on the node in your cache, and every later render reads it until you unpin.

```js
const settle = await pixl.render({ ...RENDER, outputs: ['haze'], keep: ['haze'] }, { graph, ...files, cache })
await pixl.cachePin({ node: HAZE_UID }, { cache, value: settle.objects['outputs/haze'] })
// … drag …
await pixl.cacheUnpin({ node: HAZE_UID }, { cache })
```

Traps:
- A pinned value is what the render reads, whatever changed under it. Unpin on release, and render an export with no pin.
- Pin a node whose value is the measurement, not one past it: everything between the two stops answering the slider.
- It is a native object: `close()` it after unpinning ([objects you close](../node/objects.md)).
