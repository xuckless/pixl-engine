# Planes and faces: `Segment`, `Faces`

Up: [index](index.md). Related: [prompt](prompt.md), [models](models.md), [sessions](sessions.md), [grade](../grade/index.md) (masks), [analysis](../analysis/index.md) (`MaskMeasure`), [agent](../agent/index.md).
Full docs: docs/engine/enhance-ai.md ("Segmentation", "Faces"), docs/integration.md section 7 ("Depth", "Small objects", "Faces and named masks"). Example tests: bindings/node/__test__/models.test.mjs, tests/segment.rs, tests/faces.rs.

Both are analyses of a graph's picture (`onPhoto`: [graph](../node/graph.md#an-analysis-of-a-photo)). `Segment` runs a fixed-class model once over the frame and returns each plane as a 16-bit greyscale PNG the size of that frame, ready to be a raster mask in a `convert` with the same orientation. `Faces` returns boxes, landmarks and part outlines already shaped as mask polygons. Don't threshold, resize or vectorise the planes yourself to make a mask: the mask reads the PNG and the polygons as they are.

## Planes: segment

Use: `SegmentFrame`, `ClassSegmenter`, `PlaneUpsample` (src/ai/segment.rs); `SegmentReport`, `SegmentPlane` (bindings/node/types.d.ts).

The payload states the `segmenter`, the `upsample` and the PNG settings; the frame is the picture the node reads. Write each plane's PNG to a file and pass `{ Png: path }` as a `MaskShape` `Raster` source ([masks](../grade/index.md)).

```js
const { report, objects } = await onPhoto(frame, { ImageAnalysis: { analysis: { Segment: {
  region: null, segmenter: { Classes: models.ref('dinov2-s-ade', host) },   // planes sky, vegetation, water
  upsample: { Guided: { radius: 0.02, epsilon: 0.001 } }, refine: null,
  bounds_at: 0.5, png: { compression: 'Fast', filter: 'NoFilter' }, plane_longest: null,
} } } }, { 'models/ade': model }, { signal })
report.planes.forEach((p, i) => fs.writeFileSync(path.join(workdir, `${p.name}.png`), objects[`outputs/ask/planes/${i}/png`]))
```

| Model | Planes | Upsample to send |
|---|---|---|
| `u2netp` | `subject` | `Guided` for large subjects, bilinear for small ones |
| `dinov2-s-ade` | `sky`, `vegetation`, `water` | `Guided { radius: 0.02, epsilon: 0.001 }` |
| `selfie-multiclass` | `hair`, `face_skin`, `body_skin`, `clothes` | no stated rule; it reads 256², so zoom with `region` |
| `depth-anything-v2-small` | `depth` (`quantity: 'Disparity'`, larger nearer) | `{ Resample: { kernel: 'Bilinear' } }` |
| `birefnet-lite` (on demand) | `subject` | no stated rule; send `provider: 'Cpu'` |

Traps:
- A plane is of the oriented, uncropped frame: use it in a `convert` with the same `orientation`, `lens` and `raw`, or the raster's aspect check refuses it. Don't crop or resize it to the output.
- Never send a plane back as `PngBytes` through JSON: write the `Buffer` and pass `{ Png: path }`.
- `Guided` with `radius: 0.02` erases objects under about 128 grid pixels (SAM's 1024² grid; 40 on U²-Netp's 320²): send `Bilinear` for small objects, or a smaller radius (0.004 measured safe). Luminance edges are not depth edges: depth planes go bilinear.
- `MinMax` (U²-Netp, depth) stretches a frame with nothing salient to full range: read `raw_max` (0.14 on a road photo) before trusting `coverage`.
- A depth plane is relative (normalised per frame), not metric: select by it with a `DepthRange` mask stating the plane's `quantity` ([masks](../grade/index.md)).
- `plane_longest` makes the planes at a preview size (aspect kept; above the frame's longer side is refused by `plane_longest`); `bounds` stay in frame pixels.
- `region: { x, y, width, height, margin: 0 }` (frame pixels) shows the model only that rectangle: the planes stay frame-sized, 0 outside it. It is the model's answer about the crop, not the whole frame's segmentation cut. The zoom is your decision; the engine never tiles on its own.
- `refine` (`Segment` only) snaps each plane to the frame's edges with a mask refine method ([masks](../grade/index.md)); prompt and concept planes are refined in the mask instead.
- `session_wait_ms` is `null` when the call loaded its own model; attach a loaded one ([sessions](sessions.md#keeping-a-model-loaded)).

## Faces

Use: `FacesFrame`, `FaceDetector`, `FaceLandmarker` (src/ai/faces.rs); `FaceReport`, `Face`, `FaceOutlines` (bindings/node/types.d.ts).

`Faces` takes a `detector` (`yunet-2023mar`'s ref: YuNet, grid 640) and optional `landmarks` (`face-mesh-v2`'s ref: 478 points, outlines, 52 blendshapes). Each face has `bounds` (frame pixels), `score`, five `keypoints`, `landmarks`, `outlines` and `blendshapes`. An outline is a `MaskShape` `Polygon` value as it stands (points as fractions of the frame).

```js
const { report: found } = await onPhoto(frame, { ImageAnalysis: { analysis: { Faces: {
  region: null, detector: models.ref('yunet-2023mar', host), landmarks: models.ref('face-mesh-v2', host),
} } } }, given, { signal })
const lips = found.faces.map((f) => ({ Polygon: f.outlines.lips })) // outer and inner rings, EvenOdd
```

Traps:
- `left_*` is the subject's left (the image's right of a face looking at the camera). Mirror nothing.
- The smallest face found reliably is 1/8 of the shown rectangle's longer side: for a group photo, run `Faces` again with `region` on the part that holds small faces. Coordinates stay in frame pixels.
- `inner_mouth` is the inner lip ring, not a teeth segmentation; brows are beta; blink (`eyeBlink*`) is unmeasured: a hint, never a verdict.
- `landmarks` refuses a `PixlRgb` detector space (it reads its crops in the detector's space).
- Faces come in the detector's suppression order, not sorted by size or score.
