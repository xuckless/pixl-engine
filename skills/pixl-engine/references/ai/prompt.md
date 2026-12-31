# Select by box, click or phrase: `PromptEmbedding`, `segmentPrompt`, `segmentConcept`

Up: [index](index.md). Related: [segment](segment.md), [sessions](sessions.md), [models](models.md), [grade](../grade/index.md) (masks), [node](../node/index.md).
Full docs: docs/engine/enhance-ai.md ("Prompted segmentation", "Concept segmentation"), docs/ai/sam3.md. Example tests: bindings/node/__test__/models.test.mjs, tests/segment_prompt.rs, tests/segment_concept.rs.

A prompt segmenter is an expensive image encoder run once per frame and a cheap decoder run once per prompt. PIXL keeps the encoder's answer in an embedding you own, feeds it to the decoder by reference on every drag, and returns each candidate as a PNG `Buffer` plus its raw logits for the next refinement. Don't re-run the encoder per box, and don't threshold the logits yourself: the plane is the mask.

## The embedding

Use: `ImageAnalysisKind` (src/graph/nodes/pipeline/image_analysis.rs), `embedding`, `embeddingBytes` (bindings/node/lib.d.ts), `EmbeddingProvenance` (bindings/node/types.d.ts), `PromptEncoder` (src/ai/prompt.rs).

The embedding is an analysis of the photo ([graph](../node/graph.md#an-analysis-of-a-photo)): `{ PromptEmbedding: { encoder, guide } }`. `guide` keeps the frame's luminance, which a `Guided` upsample needs (48 MB more at 24 MP). It comes back as an object; `embeddingBytes` and `embedding` store it and read it.

```js
const sam = models.ref('sam2-1-hiera-tiny', host)                    // { encoder, decoder }
const { model: encoder } = (await pixl.model({ model: sam.encoder.model })).objects
const { objects } = await onPhoto(frame, { ImageAnalysis: { analysis: { PromptEmbedding: { encoder: sam.encoder, guide: true } } } }, { 'models/sam': encoder })
const embedding = objects['outputs/ask/embedding']
fs.writeFileSync(cachePath, (await pixl.embeddingBytes({}, { embedding })).objects.bytes)
const again = (await pixl.embedding({}, { bytes: fs.readFileSync(cachePath) })).objects.embedding
```

Traps:
- One embedding per frame (orientation, lens, RAW mode). A decode reads no source, so one on another frame's embedding is not refused; the raster's aspect check is where it shows. Key your cache by the photo and its front end.
- `embedding` refuses by `bytes` whatever is not exactly `embeddingBytes`' format; on a mismatch, embed again.
- 16 MB of native memory for SAM 2.1 Tiny (more with `guide`): `close()` it when the photo closes ([objects you close](../node/objects.md)).
- Without `guide`, a decode with a `Guided` upsample is refused by `upsample`.

## Box and clicks

Use: `segmentPrompt` (bindings/node/lib.d.ts); `PromptSegmentRequest`, `PromptSegmentReport`, `PromptPlane` (bindings/node/types.d.ts); `PromptDecoder`, `Candidates` (src/ai/prompt.rs).

The `prompt` is a `rect` (fractions of the frame) and/or `points` (`{ at: { x, y }, label: 'Foreground' | 'Background' }`). `candidates` is `'All'`, `'HighestPredictedIou'` or `{ Index: n }` (no default). Each plane has `predicted_iou`, `coverage`, `bounds`, its PNG at `objects['planes/<i>/png']` and its logits at `planes/<i>/logits`: pass the logits back as the object `mask_input` to refine that selection with more clicks.

```js
const { model: decoder } = (await pixl.model({ model: sam.decoder.model })).objects
const request = {
  decoder: sam.decoder,
  prompt: { rect: { x: 0.3, y: 0.2, width: 0.25, height: 0.5 }, points: [] },
  candidates: 'HighestPredictedIou', activation: 'Sigmoid',
  upsample: { Resample: { kernel: 'Bilinear' } }, png: { compression: 'Fast', filter: 'NoFilter' },
  bounds_at: 0.5, threads: 4, plane_longest: 1024,       // a live box at preview size
}
const first = await pixl.segmentPrompt(request, { embedding, 'models/sam': decoder }, { signal: drag.signal })
const more = await pixl.segmentPrompt(
  { ...request, prompt: { rect: null, points: [{ at: { x: 0.4, y: 0.6 }, label: 'Background' }] } },
  { embedding, 'models/sam': decoder, mask_input: first.objects['planes/0/logits'] },
)
```

Traps:
- `embedding` is required (refused by `embedding`); a decoder whose `encoder` (`{ File: { sha256 } }`) is not the embedding's is refused by `decoder.encoder`. Each SAM size has its own decoder: never mix Tiny's and Base+'s.
- The loaded encoder goes to the analysis, the loaded decoder to `segmentPrompt`.
- No box and no click is refused by `prompt`; more than 64 clicks by `prompt.points`; a box outside `0..=1` by `prompt.rect`.
- In a drag, abort the previous decode with its `AbortSignal` when the box moves; render the full-size plane (`plane_longest: null`) only on release.
- Small objects: send `Bilinear`, not `Guided { radius: 0.02 }` ([segment](segment.md#planes-segment)).

## A phrase: segmentConcept

Use: `segmentConcept` (bindings/node/lib.d.ts); `ConceptSegmentRequest`, `ConceptSegmentReport`, `ConceptInstance` (bindings/node/types.d.ts).

Every instance of a phrase ("red car") on a frame, with SAM 3 or EfficientSAM3 (on-demand downloads: [models](models.md#on-demand-downloads)). The embedding comes from the same bundle's `encoder` through the same analysis; the call takes the bundle's `text_encoder` and `decoder`, and its `segment` key holds the tested `min_score`, `max_instances` and `activation`. Instances come best first, each with `score`, `rect` (fractions) and `coverage`, its PNG at `objects['instances/<i>/png']`.

```js
const sam3 = models.ref('sam3', host, { dir: sam3Dir })    // { encoder, text_encoder, decoder, segment }
const embedding = await embed(sam3.encoder)                // the analysis above, guide: false
const { report: found, objects } = await pixl.segmentConcept({
  text_encoder: sam3.text_encoder, decoder: sam3.decoder,
  prompt: { text: 'red car', exemplars: [] },
  ...sam3.segment,                                         // min_score 0.5, max_instances 64, activation 'Sigmoid'
  upsample: { Resample: { kernel: 'Bilinear' } }, bounds_at: 0.5,
  png: { compression: 'Fast', filter: 'NoFilter' }, threads: 4, plane_longest: null,
}, { embedding }, { signal })
```

Traps:
- `segment` is not a request field: spread it, don't pass `sam3` whole.
- SAM 3 is 1.75 GB: load the image encoder, make the embedding, drop that session, then load the text encoder and decoder. Set `cpu_arena: false` on the encoder (3.6 GB resident against about 9 GB).
- One instance, not a region: for "trees" or "grass" SAM 3's best instance is one tree. For stuff (sky, vegetation, water) use `Segment`'s planes ([segment](segment.md)), as the agent's router does ([agent](../agent/index.md)).
- lib.d.ts marks it untested on SAM 3's weights: judge its masks before relying on them.
